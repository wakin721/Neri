import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/privacy/privacy_gate_overlay.dart';
import 'package:neri_flutter/src/privacy/privacy_status.dart';

void main() {
  testWidgets('failed startup offers updates without opening the workspace', (
    tester,
  ) async {
    var checks = 0;
    await tester.pumpWidget(
      MaterialApp(
        home: PrivacyGateOverlay(
          status: null,
          loading: false,
          loadError: '运行库不完整',
          onCheckUpdate: () => checks++,
          onRetry: () {},
          onSave: (_) async => throw StateError('unexpected save'),
          onSaved: (_) {},
          onCloseApp: () {},
        ),
      ),
    );
    await tester.tap(find.text('检查更新'));
    expect(checks, 1);
    expect(find.text('重试'), findsOneWidget);
  });

  testWidgets('privacy loading overlay uses generic startup copy', (
    tester,
  ) async {
    const fallbackStatus = PrivacyStatus(
      agreementVersion: 'test',
      agreementAccepted: false,
      participationDecided: false,
      trainingEnabled: false,
      stats: PrivacyQueueStats(
        pending: 0,
        uploading: 0,
        uploaded: 0,
        failed: 0,
        skipped: 0,
      ),
    );

    await tester.pumpWidget(
      MaterialApp(
        home: PrivacyGateOverlay(
          status: null,
          loading: true,
          onRetry: () {},
          onSave: (_) async => fallbackStatus,
          onSaved: (_) {},
          onCloseApp: () {},
        ),
      ),
    );

    expect(find.text('程序启动中'), findsOneWidget);
    expect(find.textContaining('读取隐私设置'), findsNothing);
  });
}
