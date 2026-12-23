import 'dart:async';
import 'dart:io';

class ProjectRootResolver {
  static const int maxSearchDepth = 8;

  static Directory? find({
    required bool Function(Directory directory) isProjectRoot,
    List<Directory>? startDirectories,
  }) {
    final candidates =
        (startDirectories ??
                <Directory>[
                  Directory.current,
                  File(Platform.resolvedExecutable).parent,
                ])
            .map((directory) => directory.absolute);
    final visited = <String>{};
    for (final candidate in candidates) {
      var current = candidate;
      for (var depth = 0; depth < maxSearchDepth; depth++) {
        final path = current.path;
        if (visited.add(path) && isProjectRoot(current)) {
          return current;
        }
        final parent = current.parent;
        if (parent.path == current.path) break;
        current = parent;
      }
    }
    return null;
  }

  static Future<Directory?> findAsync({
    required FutureOr<bool> Function(Directory directory) isProjectRoot,
    List<Directory>? startDirectories,
  }) async {
    final candidates =
        (startDirectories ??
                <Directory>[
                  Directory.current,
                  File(Platform.resolvedExecutable).parent,
                ])
            .map((directory) => directory.absolute);
    final visited = <String>{};
    for (final candidate in candidates) {
      var current = candidate;
      for (var depth = 0; depth < maxSearchDepth; depth++) {
        final path = current.path;
        if (visited.add(path) && await isProjectRoot(current)) {
          return current;
        }
        final parent = current.parent;
        if (parent.path == current.path) break;
        current = parent;
      }
    }
    return null;
  }

  static File fileUnder(Directory root, List<String> parts) {
    return File(<String>[root.path, ...parts].join(Platform.pathSeparator));
  }
}
