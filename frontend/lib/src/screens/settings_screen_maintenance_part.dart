part of 'settings_screen.dart';

extension _SettingsMaintenanceController on SettingsScreenState {
  Future<void> _loadModelClassesForSelection() async {
    if (!_detectionDependenciesReady) {
      if (!mounted) return;
      _setState(() {
        _modelClassesPath = null;
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      return;
    }

    final path = _modelClassesSelectionPath();
    if (path == null || path.isEmpty) {
      if (!mounted) return;
      _setState(() {
        _modelClassesPath = null;
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      return;
    }
    if (_modelClassesPath == path && _modelClassOptions.isNotEmpty) return;

    _setState(() {
      _modelClassesPath = path;
      _loadingModelClasses = true;
    });

    try {
      final classes = await widget.apiClient.fetchModelClasses(path);
      if (!mounted || _modelClassesSelectionPath() != path) return;
      _setState(() {
        _modelClassOptions = classes;
        _loadingModelClasses = false;
      });
    } catch (error) {
      if (!mounted || _modelClassesSelectionPath() != path) return;
      _setState(() {
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      widget.onShowMessage('读取模型物种列表失败：$error');
    }
  }

  Future<void> _loadDinoStatus() async {
    if (!mounted || !widget.backendReady) return;
    final requestId = ++_dinoStatusRequestId;
    _setState(() => _loadingDinoStatus = true);
    try {
      final status = await widget.apiClient.fetchDinoComponentStatus().timeout(
        const Duration(seconds: 10),
      );
      if (!mounted || requestId != _dinoStatusRequestId) return;
      _setState(() {
        _dinoStatus = status;
        _loadingDinoStatus = false;
        if (_localDinoRuntimeChoice == null &&
            status.runtimeChoice != null &&
            status.runtimeChoice!.isNotEmpty) {
          _draft[_dinoRuntimeChoiceKey] = _normalizedDinoRuntimeChoice(
            status.runtimeChoice,
          );
        }
      });
    } catch (_) {
      if (!mounted || requestId != _dinoStatusRequestId) return;
      _setState(() {
        _dinoStatus = null;
        _loadingDinoStatus = false;
      });
    }
  }

  Future<({bool accepted, String message})> _installDinoV3({
    String? guideChoice,
    bool checkUpdate = false,
    bool repair = false,
  }) async {
    const busy = (accepted: false, message: '已有环境维护任务，请在「设置 → 环境维护」查看进度。');
    if (_maintenanceBusy) return busy;
    if (guideChoice != null &&
        (!widget.backendReady || widget.settings == null || _saving)) {
      return (accepted: false, message: '服务或设置还未就绪，请稍后重试。');
    }
    _startMaintenancePreparation(
      operation: 'install_dinov3',
      message: '正在检查联合模型组件安装环境...',
    );

    final plan = _installationPlan(guideChoice);
    final runtimeChoice = plan.runtime;
    String? updateSummary;
    final envChoice = _normalizedPytorchVersion(
      _string('pytorch_version', '自动检测'),
    );
    PackageSourceResolution? packageSource;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return busy;
      if (checkUpdate) {
        _updateMaintenancePreparation('正在检查 NeriCloud 上的联合模型更新...');
        try {
          final update = await widget.apiClient.checkDinoUpdate(runtimeChoice);
          if (!mounted) return busy;
          if (!update.available &&
              update.runtime == 'gpu' &&
              plan.acceleration != modelAccelerationPytorch &&
              widget.settings?.nvidiaGpuAvailable == true &&
              (widget.settings?.tensorrtAvailable != true ||
                  widget.settings?.tensorrtEncoderAvailable != true)) {
            repair = true;
            checkUpdate = false;
          } else if (!update.available) {
            const message = '联合模型已是最新版本。';
            widget.onShowMessage(message);
            return (accepted: true, message: message);
          } else {
            final size = (update.downloadBytes / (1024 * 1024)).ceil();
            updateSummary =
                '发现新的 ${update.runtime.toUpperCase()} 模型包，预计下载 $size MiB。'
                '校验通过后将替换当前组件，保留本地学习记录和自定义模型。';
          }
        } catch (_) {
          const message = '无法检查联合模型更新，请稍后再试。当前模型仍可使用。';
          if (mounted) widget.onShowMessage(message);
          return (accepted: false, message: message);
        }
      }
      if (guideChoice != null) {
        await _loadDinoStatus();
        final status = _dinoStatus;
        if (!mounted || status == null) {
          return (accepted: false, message: '无法读取联合模型状态，请稍后重试。');
        }
        if (status.healthy &&
            !_shouldOfferDinoVersionSwitch(status, runtimeChoice)) {
          return (
            accepted: true,
            message:
                '当前已安装 ${_dinoInstalledRuntimeLabel(status) ?? '联合模型'}，无需重复下载。',
          );
        }
      }
      _updateMaintenancePreparation('正在检测 Python 包安装源...');
      packageSource = await _resolvePackageSource();
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) {
      return (accepted: false, message: '无法确定安装源，请检查网络后重试。');
    }
    final repairing = _dinoStatus?.installed == true;
    final title = repair
        ? '修复推理环境'
        : checkUpdate
        ? '更新联合模型'
        : _dinoStatus?.healthy == true
        ? '切换联合模型版本'
        : repairing
        ? '修复联合模型组件'
        : '安装联合模型组件';
    final summary =
        updateSummary ??
        switch (runtimeChoice) {
          'cpu' =>
            '将从 NeriCloud 下载 CPU（LiteRT FP32）版本，无需安装 PyTorch。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
          'gpu' =>
            '将从 NeriCloud 下载 GPU（PyTorch）版本；若当前缺少 PyTorch 运行环境，将按设置自动补齐。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
          _ =>
            '将从 NeriCloud 下载联合模型组件：检测到支持 GPU 的硬件时安装 GPU（PyTorch）版本并按需补齐 PyTorch 环境，'
                '否则安装 CPU（LiteRT FP32）版本。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
        };
    final message = [
      if (repair) '将检查并补齐当前方案缺少的运行依赖，保留已安装模型和本地学习记录。' else summary,
      if (plan.acceleration == modelAccelerationAuto ||
          plan.acceleration == modelAccelerationTensorrtFp16)
        '在支持的 NVIDIA 显卡上，将复用或在本机生成 Larch 和 DINOv3 引擎。'
            '首次构建会从 NVIDIA、PyPI 和 MegaDetector 官方 GitHub 下载所需文件'
            '（约 2 GB，含缺失的 Larch 权重），请预留至少 4 GiB 空间。'
            '构建可能需要几分钟，失败时保留可用模型。',
    ].join('\n\n');
    final confirmed = await _confirmPythonInstallation(
      title: title,
      message: message,
    );
    if (confirmed != true || !mounted) {
      return (accepted: false, message: '已取消安装。你可以重新选择版本或稍后下载。');
    }
    if (guideChoice != null) {
      // Persist before the maintenance worker takes the backend offline.
      await widget.onSaveSettings({_dinoRuntimeChoiceKey: runtimeChoice});
      if (!mounted) return busy;
      _localDinoRuntimeChoice = runtimeChoice;
      _draft[_dinoRuntimeChoiceKey] = runtimeChoice;
    }

    _setState(() {
      _maintainingDino = true;
      _maintenanceOperation = 'install_dinov3';
      _maintenanceMessage = checkUpdate
          ? '正在启动联合模型更新...'
          : repairing
          ? '正在启动联合模型组件修复...'
          : '正在启动联合模型组件安装...';
    });
    try {
      final response = await widget.apiClient.installDinoV3(
        envChoice: envChoice,
        packageSource: packageSource.source,
        runtimeChoice: runtimeChoice,
        acceleration: plan.acceleration,
        repairOnly: repair,
      );
      if (!mounted) return busy;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'install_dinov3'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
      return (
        accepted: true,
        message: '安装任务已提交，可继续体验。请在「设置 → 环境维护」查看进度，安装完成后再开始处理。',
      );
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动联合模型组件安装失败');
      return (accepted: false, message: '启动联合模型安装失败：$error');
    }
  }

  Future<void> _removeDinoV3() async {
    if (_maintenanceBusy) return;
    final confirmed = await _confirmMaintenance(
      title: '删除联合模型组件',
      message:
          '将删除 res/model/DINOv3 中的联合模型组件文件。\n\n'
          '共享 PyTorch 环境不会删除；人工校验记录与补图数据会保留。',
      confirmLabel: '删除',
    );
    if (confirmed != true || !mounted) return;

    _setState(() {
      _maintainingDino = true;
      _maintenanceOperation = 'remove_dinov3';
      _maintenanceMessage = '正在启动联合模型组件删除...';
    });
    try {
      final response = await widget.apiClient.removeDinoV3();
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'remove_dinov3'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动联合模型组件删除失败');
    }
  }

  Future<bool?> _resolveIntelDriverInstall(String envChoice) async {
    try {
      final plan = await widget.apiClient.fetchPytorchInstallPlan(envChoice);
      if (!mounted) return null;
      if (!plan.needsIntelDriver) return false;

      final deviceText = plan.intelDeviceName.isEmpty
          ? 'Intel GPU'
          : plan.intelDeviceName;
      final confirmed = await _confirmMaintenance(
        title: '需要安装 Intel 显卡驱动',
        message:
            '将安装 Intel XPU 版本 PyTorch，但当前检测到 $deviceText 尚未安装可用的 Intel 官方显卡驱动。\n\n是否先从 Intel 官网下载并运行显卡驱动安装程序？安装过程中可能出现 Windows 权限确认，完成后可能需要重启。',
        confirmLabel: '下载并安装驱动',
      );
      if (!mounted || confirmed != true) return null;
      return true;
    } catch (error) {
      widget.onShowMessage('检测 Intel 显卡驱动失败：$error');
      return null;
    }
  }

  Future<void> _installPytorch() async {
    if (_maintenanceBusy) return;
    _startMaintenancePreparation(
      operation: 'install_pytorch',
      message: '正在检查环境维护状态...',
    );

    final envChoice = _normalizedPytorchVersion(
      _string('pytorch_version', '自动检测'),
    );
    late final PackageSourceResolution? packageSource;
    late final bool? installIntelDriver;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源和运行环境...');
      final checks = await Future.wait<Object?>([
        _resolvePackageSource(),
        _resolveIntelDriverInstall(envChoice),
      ]);
      packageSource = checks[0] as PackageSourceResolution?;
      installIntelDriver = checks[1] as bool?;
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    if (installIntelDriver == null || !mounted) return;

    final installStep = installIntelDriver
        ? '将先从 Intel 官网下载并运行显卡驱动安装程序，再使用${packageSource.label}重新安装适用于$envChoice的 PyTorch。'
        : '将使用${packageSource.label}重新安装适用于$envChoice的 PyTorch。';
    final confirmed = await _confirmPythonInstallation(
      title: '安装 PyTorch',
      message: installStep,
    );
    if (confirmed != true) return;

    final installUltralytics = _missingYoloDependencies.contains('ultralytics')
        ? await _confirmInstallUltralyticsWithPytorch(packageSource.label)
        : false;
    if (installUltralytics == null || !mounted) return;

    _setState(() {
      _installingPytorch = true;
      _maintenanceOperation = installUltralytics
          ? 'install_yolo_dependencies'
          : 'install_pytorch';
      _maintenanceMessage = installUltralytics
          ? '正在启动 PyTorch 和 ultralytics 安装...'
          : '正在启动 PyTorch 安装...';
    });
    try {
      final response = installUltralytics
          ? await widget.apiClient.installYoloDependencies(
              envChoice: envChoice,
              packageSource: packageSource.source,
              installIntelDriver: installIntelDriver,
            )
          : await widget.apiClient.installPytorch(
              envChoice,
              packageSource: packageSource.source,
              installIntelDriver: installIntelDriver,
            );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? (installUltralytics
                  ? 'install_yolo_dependencies'
                  : 'install_pytorch')
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 PyTorch 安装失败');
    }
  }

  Future<bool?> _confirmInstallUltralyticsWithPytorch(String sourceLabel) {
    return showDialog<bool?>(
      context: context,
      builder: (context) => AlertDialog(
        scrollable: true,
        insetPadding: _settingsDialogInsetPadding(context),
        title: const NeriDialogTitle(
          icon: Icons.extension_rounded,
          title: '同时安装 ultralytics？',
        ),
        content: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 460),
          child: Text(
            '当前未安装 ultralytics。它是 YOLO 检测需要的运行库。\n\n是否在安装 PyTorch 后继续从$sourceLabel安装 ultralytics？',
            style: Theme.of(
              context,
            ).textTheme.bodyMedium?.copyWith(height: 1.5),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(null),
            child: const Text('取消'),
          ),
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('仅安装 PyTorch'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('同时安装'),
          ),
        ],
      ),
    );
  }

  Future<void> _installYoloDependencies() async {
    if (_maintenanceBusy) return;
    _startMaintenancePreparation(
      operation: 'install_yolo_dependencies',
      message: '正在检查环境维护状态...',
    );

    const envChoice = '自动检测';
    late final PackageSourceResolution? packageSource;
    late final bool? installIntelDriver;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源和运行环境...');
      final checks = await Future.wait<Object?>([
        _resolvePackageSource(),
        _resolveIntelDriverInstall(envChoice),
      ]);
      packageSource = checks[0] as PackageSourceResolution?;
      installIntelDriver = checks[1] as bool?;
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    if (installIntelDriver == null || !mounted) return;

    final driverStep = installIntelDriver
        ? '安装时会先从 Intel 官网下载并运行显卡驱动安装程序，再使用${packageSource.label}及对应硬件版本的 PyTorch wheel 源自动安装适用的 PyTorch，然后从${packageSource.label}安装 ultralytics。'
        : '安装时会使用${packageSource.label}及对应硬件版本的 PyTorch wheel 源自动安装适用的 PyTorch，然后从${packageSource.label}安装 ultralytics。';
    final missingText = _missingYoloDependenciesLabel.isEmpty
        ? 'YOLO 处理依赖'
        : _missingYoloDependenciesLabel;
    final confirmed = await _confirmPythonInstallation(
      title: '安装 YOLO 检测库',
      message: '当前缺少：$missingText。\n\n$driverStep',
    );
    if (confirmed != true || !mounted) return;

    _setState(() {
      _installingPytorch = true;
      _maintenanceOperation = 'install_yolo_dependencies';
      _maintenanceMessage = '正在启动 YOLO 依赖安装...';
    });
    try {
      final response = await widget.apiClient.installYoloDependencies(
        envChoice: envChoice,
        packageSource: packageSource.source,
        installIntelDriver: installIntelDriver,
      );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'install_yolo_dependencies'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 YOLO 依赖安装失败');
    }
  }

  Future<PackageSourceResolution?> _resolvePackageSource() async {
    try {
      return await widget.apiClient.resolvePackageSource(
        _string('package_source', 'auto'),
      );
    } catch (error) {
      widget.onShowMessage('检测 Python 包安装源失败：$error');
      return null;
    }
  }

  String _normalizedPytorchVersion(String value) {
    if (!_xpuEnabled && value.toUpperCase().contains('XPU')) {
      return '自动检测';
    }
    return value;
  }

  String _normalizedUpdateSource(String value) {
    final normalized = value.trim().toLowerCase();
    return const {'auto', 'domestic', 'github'}.contains(normalized)
        ? normalized
        : 'auto';
  }

  void _startMaintenancePreparation({
    required String operation,
    required String message,
  }) {
    _setState(() {
      _maintenancePreparationOperation = operation;
      _maintenanceMessage = message;
      _maintenanceProgress = null;
    });
  }

  void _updateMaintenancePreparation(String message) {
    if (!mounted || _maintenancePreparationOperation == null) return;
    _setState(() => _maintenanceMessage = message);
  }

  void _finishMaintenancePreparation() {
    if (!mounted || _maintenancePreparationOperation == null) return;
    _setState(() {
      _maintenancePreparationOperation = null;
      if (!_maintenanceInProgress) {
        _maintenanceMessage = null;
        _maintenanceProgress = null;
      }
    });
  }

  Future<void> _reinstallPythonPackage() async {
    if (_maintenanceBusy) return;
    final packageSpec = _packageController.text.trim();
    if (packageSpec.isEmpty) {
      widget.onShowMessage('请输入要重新安装的 Python 包名。');
      return;
    }

    _startMaintenancePreparation(
      operation: 'reinstall_package',
      message: '正在检查环境维护状态...',
    );
    PackageSourceResolution? packageSource;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源...');
      packageSource = await _resolvePackageSource();
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    final confirmed = await _confirmPythonInstallation(
      title: '安装 Python 库',
      message:
          '将使用${packageSource.label}通过 toolkit\\python.exe 强制重新安装 $packageSpec。',
    );
    if (confirmed != true) return;

    _setState(() {
      _reinstallingPackage = true;
      _maintenanceOperation = 'reinstall_package';
      _maintenanceMessage = '正在启动 Python 包重新安装...';
    });
    try {
      final response = await widget.apiClient.reinstallPythonPackage(
        packageSpec,
        packageSource.source,
      );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'reinstall_package'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 Python 包重新安装失败');
    }
  }

  Future<void> _handleMaintenanceStartFailure(
    Object error,
    String prefix,
  ) async {
    if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
    if (!mounted) return;
    _setState(() {
      _installingPytorch = false;
      _reinstallingPackage = false;
      _maintainingDino = false;
      _maintenanceOperation = null;
      _maintenanceMessage = null;
      _maintenanceProgress = null;
      _maintenanceStatusPath = null;
    });
    widget.onShowMessage('$prefix：$error');
  }

  Future<bool> _resumeMaintenanceWatchIfActive({bool announce = false}) async {
    MaintenanceStatus? status;
    try {
      status = await widget.apiClient.fetchMaintenanceStatus().timeout(
        const Duration(seconds: 1),
      );
    } catch (_) {
      status = await _maintenanceStatusStore.tryRead(
        path: _maintenanceStatusPath,
      );
    }
    if (!mounted ||
        status == null ||
        !_maintenanceStatusStore.isActive(status)) {
      return false;
    }

    final operation = status.operation ?? '';
    if (!const {
      'install_pytorch',
      'install_yolo_dependencies',
      'reinstall_package',
      'install_dinov3',
      'remove_dinov3',
    }.contains(operation)) {
      return false;
    }
    _startMaintenanceWatch(
      operation: operation,
      message: status.message,
      progress: status.progress,
      statusPath: status.statusPath ?? _maintenanceStatusStore.statusFile.path,
    );
    if (announce) widget.onShowMessage('已恢复正在执行的环境维护任务。');
    return true;
  }

  void _startMaintenanceWatch({
    required String operation,
    required String message,
    required int progress,
    String? statusPath,
  }) {
    _maintenanceTimer?.cancel();
    _setState(() {
      _maintenanceOperation = operation;
      _maintenanceMessage = message.isEmpty ? '正在安装...' : message;
      _maintenanceProgress = progress.clamp(0, 100) / 100;
      _maintenanceStatusPath = statusPath;
      _installingPytorch =
          operation == 'install_pytorch' ||
          operation == 'install_yolo_dependencies';
      _reinstallingPackage = operation == 'reinstall_package';
      _maintainingDino =
          operation == 'install_dinov3' || operation == 'remove_dinov3';
    });
    _maintenanceTimer = Timer.periodic(
      const Duration(seconds: 2),
      (_) => unawaited(_pollMaintenanceStatus()),
    );
    unawaited(_pollMaintenanceStatus());
  }

  Future<void> _pollMaintenanceStatus() async {
    if (!_maintenanceInProgress || _pollingMaintenance) return;
    _pollingMaintenance = true;
    try {
      late final MaintenanceStatus status;
      try {
        status = await widget.apiClient.fetchMaintenanceStatus().timeout(
          const Duration(seconds: 5),
        );
      } catch (_) {
        final local = await _maintenanceStatusStore.read(
          path: _maintenanceStatusPath,
        );
        status = await _maintenanceStatusStore.checkWorker(local);
      }
      if (!mounted || !_maintenanceInProgress) return;
      final operation = status.operation ?? _maintenanceOperation;
      final message = status.message.isEmpty
          ? (_maintenanceMessage ?? '正在安装...')
          : status.message;
      if (_maintenanceStatusStore.isActive(status)) {
        _setState(() {
          _maintenanceOperation = operation;
          _maintenanceMessage = message;
          _maintenanceProgress = status.progress / 100;
          _maintenanceStatusPath = status.statusPath ?? _maintenanceStatusPath;
          _installingPytorch =
              operation == 'install_pytorch' ||
              operation == 'install_yolo_dependencies';
          _reinstallingPackage = operation == 'reinstall_package';
          _maintainingDino =
              operation == 'install_dinov3' || operation == 'remove_dinov3';
        });
        return;
      }

      await _finishOrRecoverMaintenance(status, message);
    } catch (_) {
      if (!mounted || !_maintenanceInProgress) return;
      _setState(() {
        _maintenanceMessage = '正在安装，暂时无法读取最新进度；Python 后端完成后会自动重启...';
      });
    } finally {
      _pollingMaintenance = false;
    }
  }

  bool _isInterruptedMaintenance(MaintenanceStatus status) =>
      status.state == 'failed' &&
      status.error == 'maintenance worker is no longer running';

  Future<void> _finishOrRecoverMaintenance(
    MaintenanceStatus status,
    String fallbackMessage,
  ) async {
    final recover = widget.onRecoverBackendAfterMaintenanceInterruption;
    if (!_isInterruptedMaintenance(status) || recover == null) {
      _finishMaintenanceWatch(fallbackMessage);
      return;
    }

    _maintenanceTimer?.cancel();
    _maintenanceTimer = null;
    const recoveryMessage = '环境维护任务异常中断，正在自动恢复 Python 后端...';
    _setState(() {
      _maintenanceMessage = recoveryMessage;
      _maintenanceProgress = null;
    });
    widget.onShowMessage(recoveryMessage);

    MaintenanceBackendRecoveryResult result;
    try {
      result = await recover();
    } catch (_) {
      result = MaintenanceBackendRecoveryResult.notReady;
    }
    if (!mounted) return;

    final finishedMessage = switch (result) {
      MaintenanceBackendRecoveryResult.ready => '环境维护任务异常中断，Python 后端已自动恢复。',
      MaintenanceBackendRecoveryResult.notReady =>
        '环境维护任务异常中断，Python 后端尚未就绪，请稍后重试或重新启动 Neri。',
      MaintenanceBackendRecoveryResult.cancelled =>
        '环境维护任务异常中断，已取消自动恢复 Python 后端。',
    };
    _finishMaintenanceWatch(finishedMessage);
  }

  bool get _maintenanceInProgress =>
      _installingPytorch || _reinstallingPackage || _maintainingDino;
  bool get _maintenanceBusy =>
      _maintenancePreparationOperation != null || _maintenanceInProgress;

  void _finishMaintenanceWatch(String message) {
    final finishedOperation = _maintenanceOperation;
    _maintenanceTimer?.cancel();
    _maintenanceTimer = null;
    _setState(() {
      _installingPytorch = false;
      _reinstallingPackage = false;
      _maintainingDino = false;
      _maintenanceOperation = null;
      _maintenanceMessage = null;
      _maintenanceProgress = null;
      _maintenanceStatusPath = null;
    });
    if (message.isNotEmpty) widget.onShowMessage(message);
    if (finishedOperation == 'install_dinov3' ||
        finishedOperation == 'remove_dinov3') {
      unawaited(
        Future<void>.delayed(const Duration(seconds: 1), _loadDinoStatus),
      );
    }
  }

  Future<bool?> _confirmMaintenance({
    required String title,
    required String message,
    required String confirmLabel,
  }) {
    return showDialog<bool>(
      context: context,
      builder: (context) {
        final theme = Theme.of(context);
        final scheme = theme.colorScheme;
        final danger = confirmLabel == '删除';
        return AlertDialog(
          scrollable: true,
          insetPadding: _settingsDialogInsetPadding(context),
          title: NeriDialogTitle(
            icon: danger
                ? Icons.delete_outline_rounded
                : Icons.construction_rounded,
            title: title,
            danger: danger,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 460),
            child: Text(
              message,
              style: theme.textTheme.bodyMedium?.copyWith(height: 1.5),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: danger
                  ? FilledButton.styleFrom(
                      backgroundColor: scheme.error,
                      foregroundColor: scheme.onError,
                    )
                  : null,
              onPressed: () => Navigator.of(context).pop(true),
              child: Text(confirmLabel),
            ),
          ],
        );
      },
    );
  }

  Future<bool?> _confirmPythonInstallation({
    required String title,
    required String message,
  }) {
    return _confirmMaintenance(
      title: title,
      message:
          '$message\n\n'
          '安装完成后 Python 后端会自动重启，期间界面可能短暂显示后端离线。',
      confirmLabel: '开始安装',
    );
  }

  void _openExternalUrl(String url) {
    unawaited(
      ExternalTargetLauncher.open(url).then<void>(
        (result) {
          if (result == null) widget.onShowMessage(url);
        },
        onError: (Object _) {
          widget.onShowMessage(url);
        },
      ),
    );
  }

  Future<void> _setDebugMode(bool enabled) async {
    final previous = _bool(_debugModeKey);
    if (_debugModeSaving || previous == enabled) {
      if (previous && enabled) widget.onShowMessage('调试模式已开启');
      return;
    }

    _setState(() {
      _debugModeSaving = true;
      _draft[_debugModeKey] = enabled;
    });

    try {
      await widget.onSaveSettings(<String, dynamic>{_debugModeKey: enabled});
      if (!mounted) return;
      _setState(() => _debugModeSaving = false);
      widget.onShowMessage(enabled ? '调试模式已开启' : '调试模式已关闭');
    } catch (_) {
      if (!mounted) return;
      _setState(() {
        _draft[_debugModeKey] = previous;
        _debugModeSaving = false;
      });
    }
  }

  Future<void> _refreshModelCatalog() async {
    await widget.onSaveSettings(Map<String, dynamic>.from(_draft));
  }
}
