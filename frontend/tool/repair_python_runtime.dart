// One-time bootstrap for versions whose update UI requires a healthy backend.
// Build with dart compile exe tool/repair_python_runtime.dart -o Neri-Repair.exe.
import 'dart:io';

import 'package:neri_flutter/src/python_runtime_guard.dart';

Future<void> main(List<String> args) async {
  final root = args.isEmpty
      ? File(Platform.resolvedExecutable).parent
      : Directory(args.single).absolute;
  try {
    if (!Platform.isWindows ||
        !File.fromUri(root.uri.resolve('Neri.exe')).existsSync() ||
        !File.fromUri(
          root.uri.resolve('system/backend/main.py'),
        ).existsSync()) {
      throw const FormatException('请把修复工具放到 Windows 版 Neri.exe 旁边再运行。');
    }
    stdout.writeln('正在检查 ${root.path} 的 Python 运行库…');
    await PythonRuntimeGuard.ensureReady(root);
    stdout.writeln('运行库检查通过。现在可以启动 Neri 并检查更新。');
  } catch (error) {
    stderr.writeln('检查未通过。$error');
    exitCode = 1;
  }
  if (args.isEmpty && stdin.hasTerminal) {
    stdout.write('按回车键关闭窗口。');
    stdin.readLineSync();
  }
}
