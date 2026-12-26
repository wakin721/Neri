import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/local_maintenance_status.dart';

class TestStatusStore extends LocalMaintenanceStatusStore {
  TestStatusStore(Directory root) : super(logsDirectory: root);

  bool running = false;

  @override
  Future<bool> isWorkerRunning(MaintenanceStatus status) async => running;
}

void main() {
  late Directory logs;
  late TestStatusStore store;

  setUp(() async {
    logs = await Directory.systemTemp.createTemp('neri-maintenance-');
    store = TestStatusStore(logs);
  });
  tearDown(() => logs.delete(recursive: true));

  Future<MaintenanceStatus> publish(String state, {int? pid = 123}) async {
    await store.statusFile.writeAsString(
      jsonEncode({
        'state': state,
        'operation': 'install_pytorch',
        'progress': 62,
        'maintenance_pid': pid,
      }),
    );
    return store.read();
  }

  test('recognizes isolated module and legacy maintenance workers', () {
    final pattern = LocalMaintenanceStatusStore.workerCommand;
    for (final entry in [
      'system.backend.maintenance',
      'system.backend.dinov3_maintenance',
      r'"C:\Neri folder\system\backend\maintenance.py"',
      '/tmp/neri/system/backend/dinov3_maintenance.py',
    ]) {
      expect(
        pattern.hasMatch('python $entry --operation install_pytorch'),
        isTrue,
      );
    }
    expect(
      pattern.hasMatch(
        'python system.backend.maintenance_debug --operation test',
      ),
      isFalse,
    );
    expect(
      pattern.hasMatch('python system.backend.maintenance --help'),
      isFalse,
    );
  });

  test('only repeated misses interrupt the same worker', () async {
    final active = await publish('running');
    await store.checkWorker(active);
    await store.checkWorker(active);
    store.running = true;
    expect((await store.checkWorker(active)).state, 'running');
    store.running = false;
    expect((await store.checkWorker(active)).state, 'running');
    expect((await store.checkWorker(active)).state, 'running');
    final failed = await store.checkWorker(active);
    expect(failed.state, 'failed');
    expect(failed.progress, 62);
    expect((await store.read()).state, 'failed');
    expect(logs.listSync().where((f) => f.path.endsWith('.tmp')), isEmpty);
  });

  test(
    'a completed task or new worker survives a stale process check',
    () async {
      for (final state in ['completed', 'starting']) {
        final active = await publish('running');
        await store.checkWorker(active);
        await store.checkWorker(active);
        await publish(state, pid: state == 'starting' ? 321 : 123);
        expect((await store.checkWorker(active)).state, state);
        expect((await store.read()).state, state);
      }
    },
  );

  test(
    'a live installer prevents interruption after the worker exits',
    () async {
      final active = await publish('running');
      final lock = await File(
        '${store.statusFile.path}.lock',
      ).open(mode: FileMode.append);
      try {
        await lock.lock(FileLock.exclusive, 1, 2);
        for (var i = 0; i < 3; i++) {
          expect((await store.checkWorker(active)).state, 'running');
        }
        expect((await store.read()).state, 'running');
      } finally {
        await lock.close();
      }
      expect((await store.checkWorker(active)).state, 'failed');
    },
    skip: !Platform.isWindows,
  );

  test('a task without a PID has a bounded startup grace period', () async {
    final active = await publish('starting', pid: null);
    for (var i = 0; i < 3; i++) {
      expect((await store.checkWorker(active)).state, 'starting');
    }
    await store.statusFile.setLastModified(
      DateTime.now().subtract(const Duration(minutes: 2)),
    );
    expect((await store.checkWorker(active)).state, 'failed');
  });
}
