import 'dart:io';

class ExternalTargetCommand {
  const ExternalTargetCommand(this.executable, this.arguments);

  final String executable;
  final List<String> arguments;

  Future<ProcessResult> run() => Process.run(executable, arguments);
}

class ExternalTargetLauncher {
  static ExternalTargetCommand? commandFor(
    String target, {
    bool? isWindows,
    bool? isMacOS,
    bool? isLinux,
  }) {
    if (isWindows ?? Platform.isWindows) {
      return ExternalTargetCommand('cmd', <String>['/c', 'start', '', target]);
    }
    if (isMacOS ?? Platform.isMacOS) {
      return ExternalTargetCommand('open', <String>[target]);
    }
    if (isLinux ?? Platform.isLinux) {
      return ExternalTargetCommand('xdg-open', <String>[target]);
    }
    return null;
  }

  static Future<ProcessResult?> open(String target) async {
    final command = commandFor(target);
    if (command == null) return null;
    return command.run();
  }
}
