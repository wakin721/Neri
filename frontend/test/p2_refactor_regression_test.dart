import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/utils/external_target_launcher.dart';
import 'package:neri_flutter/src/utils/media_file_types.dart';
import 'package:neri_flutter/src/utils/project_root_resolver.dart';
import 'package:neri_flutter/src/utils/settings_value_reader.dart';

void main() {
  group('ProjectRootResolver', () {
    late Directory workspace;

    setUp(() {
      workspace = Directory.systemTemp.createTempSync('neri_project_root_');
    });

    tearDown(() {
      if (workspace.existsSync()) {
        workspace.deleteSync(recursive: true);
      }
    });

    test('walks upward to the nearest matching project root', () {
      final project = Directory(
        ProjectRootResolver.fileUnder(workspace, ['project']).path,
      )..createSync(recursive: true);
      final marker = ProjectRootResolver.fileUnder(project, [
        'system',
        'backend',
        'main.py',
      ]);
      marker.parent.createSync(recursive: true);
      marker.writeAsStringSync('');
      final nested = Directory(
        ProjectRootResolver.fileUnder(project, ['a', 'b', 'c']).path,
      )..createSync(recursive: true);

      final resolved = ProjectRootResolver.find(
        startDirectories: [nested],
        isProjectRoot: (directory) => ProjectRootResolver.fileUnder(directory, [
          'system',
          'backend',
          'main.py',
        ]).existsSync(),
      );

      expect(resolved?.absolute.path, project.absolute.path);
    });

    test('stops after the configured parent search depth', () {
      final marker = ProjectRootResolver.fileUnder(workspace, [
        'system',
        'backend',
        'main.py',
      ]);
      marker.parent.createSync(recursive: true);
      marker.writeAsStringSync('');
      var nested = workspace;
      for (var index = 0; index < ProjectRootResolver.maxSearchDepth; index++) {
        nested = Directory(
          ProjectRootResolver.fileUnder(nested, ['level$index']).path,
        )..createSync();
      }

      final resolved = ProjectRootResolver.find(
        startDirectories: [nested],
        isProjectRoot: (directory) => ProjectRootResolver.fileUnder(directory, [
          'system',
          'backend',
          'main.py',
        ]).existsSync(),
      );

      expect(resolved, isNull);
    });
  });

  group('media_file_types', () {
    test('normalizes image and video types without dots or case', () {
      expect(isImageFileType('.PNG'), isTrue);
      expect(isVideoFileType(' M4V '), isTrue);
      expect(isVideoFileType('ts'), isTrue);
      expect(
        isVideoFileType('m4v', extensions: previewVideoMediaExtensions),
        isFalse,
      );
      expect(
        isVideoFileType('mp4', extensions: previewVideoMediaExtensions),
        isTrue,
      );
      expect(isMediaFileType('webp'), isTrue);
      expect(isMediaFileType('tif'), isFalse);
      expect(isMediaFileType(''), isFalse);
    });

    test('supports full paths using the final extension', () {
      expect(isSupportedMediaPath(r'C:\photos\burst\bird.WEBM'), isTrue);
      expect(isSupportedMediaPath('/photos/burst/bird.jpeg'), isTrue);
      expect(isSupportedMediaPath('/photos/burst/bird.tif'), isFalse);
      expect(isSupportedMediaPath('/photos/burst/bird'), isFalse);
    });
  });

  group('ExternalTargetLauncher.commandFor', () {
    test('maps platforms to the existing shell commands', () {
      final windows = ExternalTargetLauncher.commandFor(
        'https://example.com',
        isWindows: true,
        isMacOS: false,
        isLinux: false,
      );
      final mac = ExternalTargetLauncher.commandFor(
        '/tmp/log.txt',
        isWindows: false,
        isMacOS: true,
        isLinux: false,
      );
      final linux = ExternalTargetLauncher.commandFor(
        '/tmp/log.txt',
        isWindows: false,
        isMacOS: false,
        isLinux: true,
      );
      final unsupported = ExternalTargetLauncher.commandFor(
        '/tmp/log.txt',
        isWindows: false,
        isMacOS: false,
        isLinux: false,
      );

      expect(windows?.executable, 'cmd');
      expect(windows?.arguments, ['/c', 'start', '', 'https://example.com']);
      expect(mac?.executable, 'open');
      expect(mac?.arguments, ['/tmp/log.txt']);
      expect(linux?.executable, 'xdg-open');
      expect(linux?.arguments, ['/tmp/log.txt']);
      expect(unsupported, isNull);
    });
  });

  group('SettingsValueReader', () {
    test('preserves shared and screen-specific numeric conversions', () {
      final values = <String, dynamic>{
        'tiny': 3.9,
        'text': '42',
        'counts': <String, dynamic>{
          'a': 2.8,
          'b': '7',
          'c': <String, dynamic>{},
        },
      };

      expect(SettingsValueReader.asInt(values, 'tiny', 0), 3);
      expect(
        SettingsValueReader.asInt(values, 'tiny', 0, roundNonInt: true),
        4,
      );
      expect(SettingsValueReader.asInt(values, 'text', 0), 42);
      expect(
        SettingsValueReader.asIntMap(values, 'counts', roundNonInt: true),
        {'a': 3, 'b': 7, 'c': 0},
      );
    });

    test('keeps bool, double, string and list fallbacks stable', () {
      final values = <String, dynamic>{
        'enabled': 'TRUE',
        'ratio': '0.75',
        'blank': '  ',
        'items': <dynamic>[1, 'two'],
      };
      const fallbackItems = <String>['fallback'];

      expect(SettingsValueReader.asBool(values, 'enabled', false), isTrue);
      expect(SettingsValueReader.asDouble(values, 'ratio', 0), 0.75);
      expect(
        SettingsValueReader.asString(
          values,
          'blank',
          'default',
          requireNonEmpty: true,
        ),
        'default',
      );
      expect(SettingsValueReader.asString(values, 'blank', 'default'), '  ');
      expect(SettingsValueReader.asStringList(values, 'items', fallbackItems), [
        '1',
        'two',
      ]);

      final copied = SettingsValueReader.asStringList(
        const <String, dynamic>{},
        'missing',
        fallbackItems,
        copyFallback: true,
      );
      copied.add('changed');
      expect(fallbackItems, ['fallback']);
    });
  });
}
