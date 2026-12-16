import 'dart:async';

import 'package:flutter/foundation.dart';

import 'api_client.dart';
import 'models/model_sync_status.dart';

typedef ModelCatalogChangedCallback = Future<void> Function();

class ModelSyncController extends ChangeNotifier {
  ModelSyncController(
    this._client, {
    this.pollInterval = const Duration(milliseconds: 500),
    required ModelCatalogChangedCallback onCatalogChanged,
  }) : _onCatalogChanged = onCatalogChanged;

  final NeriApiClient _client;
  final Duration pollInterval;
  final ModelCatalogChangedCallback _onCatalogChanged;

  Timer? _pollTimer;
  ModelSyncStatus? _status;
  Object? _pendingRead;
  bool _disposed = false;
  String? _catalogRefreshKey;
  int _failedReads = 0;
  String? _warning;

  static const _warningThreshold = 3;
  static const _reconnectInterval = Duration(seconds: 5);

  ModelSyncStatus? get status => _status;
  String? get warning => _warning;
  bool get reconnecting => _failedReads > 0;

  Future<ModelSyncStatus> runNow() async {
    // An explicit manual retry supersedes any outstanding startup read.
    _stopPolling();
    _pendingRead = null;
    final ModelSyncStatus started;
    try {
      started = await _client.runModelSync();
    } on Exception {
      if (reconnecting) _schedulePoll();
      rethrow;
    }
    if (_disposed) return started;
    _setStatus(started);
    if (started.isActive) {
      _schedulePoll();
    } else {
      await _refreshCatalogOnce(started);
    }
    return started;
  }

  void _schedulePoll() {
    if (_disposed) return;
    _stopPolling();
    final delay = _failedReads >= _warningThreshold
        ? _reconnectInterval
        : pollInterval;
    _pollTimer = Timer(delay, () => unawaited(refreshStatus()));
  }

  void _stopPolling() {
    _pollTimer?.cancel();
    _pollTimer = null;
  }

  Future<ModelSyncStatus?> refreshStatus() async {
    if (_disposed || _pendingRead != null) return _status;
    _stopPolling();
    final token = _pendingRead = Object();
    try {
      final previousWasActive = _status?.isActive == true;
      final wasReconnecting = reconnecting;
      final ModelSyncStatus next;
      try {
        next = await _client.fetchModelSyncStatus();
      } on Exception catch (error) {
        if (_disposed || token != _pendingRead) return _status;
        // A failed GET says nothing about the sync job. Never replay its POST.
        _failedReads++;
        if (_failedReads == _warningThreshold) {
          debugPrint('Model sync status unavailable: $error');
          _warning = '暂时无法读取模型同步状态，正在自动重试。';
          notifyListeners();
        }
        _schedulePoll();
        return _status;
      }
      if (_disposed || token != _pendingRead) return _status;
      _setStatus(next);
      if (next.isActive) {
        _schedulePoll();
      } else if (previousWasActive ||
          (wasReconnecting && next.state == 'completed')) {
        try {
          await _refreshCatalogOnce(next);
        } on Exception catch (error) {
          if (!_disposed && token == _pendingRead) {
            debugPrint('Model catalog refresh failed: $error');
            _warning = '模型列表刷新失败，请重新打开设置检查模型。';
            notifyListeners();
          }
        }
      }
      return next;
    } finally {
      if (_pendingRead == token) _pendingRead = null;
    }
  }

  void _setStatus(ModelSyncStatus value) {
    _failedReads = 0;
    _warning = null;
    _status = value;
    if (!_disposed) notifyListeners();
  }

  Future<void> _refreshCatalogOnce(ModelSyncStatus terminalStatus) async {
    final key =
        terminalStatus.runId ??
        terminalStatus.manifestId ??
        terminalStatus.lastSuccessfulSync ??
        terminalStatus.state;
    if (_catalogRefreshKey == key) return;
    await _onCatalogChanged();
    _catalogRefreshKey = key;
  }

  @override
  void dispose() {
    _disposed = true;
    _stopPolling();
    super.dispose();
  }
}
