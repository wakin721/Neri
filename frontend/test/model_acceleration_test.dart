import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/model_acceleration.dart';
import 'package:neri_flutter/src/models/settings.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';

NeriSettings _settings({
  List<ModelInfo> models = const <ModelInfo>[],
  List<ModelInfo> classificationModels = const <ModelInfo>[],
  Map<String, dynamic> settings = const <String, dynamic>{},
  bool gpuAvailable = false,
  bool pytorchAvailable = true,
  bool litertAvailable = false,
  bool detectionReady = true,
  bool nvidiaGpuAvailable = false,
  bool tensorrtAvailable = false,
  bool tensorrtEncoderAvailable = false,
  String? tensorrtModelPath,
}) {
  return NeriSettings(
    appTitle: 'Neri',
    appVersion: 'test',
    supportedImageExtensions: const <String>['.jpg'],
    supportedVideoExtensions: const <String>['.mp4'],
    modelDirectory: 'res/model/detect',
    classificationModelDirectory: 'res/model/cls',
    availableModels: models,
    availableClassificationModels: classificationModels,
    speciesTypes: const <String, String>{},
    settings: settings,
    gpuAvailable: gpuAvailable,
    missingYoloDependencies: const <String>[],
    pytorchAvailable: pytorchAvailable,
    litertAvailable: litertAvailable,
    detectionReady: detectionReady,
    nvidiaGpuAvailable: nvidiaGpuAvailable,
    tensorrtAvailable: tensorrtAvailable,
    tensorrtEncoderAvailable: tensorrtEncoderAvailable,
    tensorrtModelPath: tensorrtModelPath,
  );
}

Future<NeriApiClient> _pumpSettings(
  WidgetTester tester,
  NeriSettings settings,
) async {
  final api = NeriApiClient(
    httpClient: MockClient((request) async {
      if (request.url.path == '/api/models/classes') {
        return http.Response('[]', 200);
      }
      return http.Response('{}', 200);
    }),
  );
  final theme = ValueNotifier(const ThemeSettings());
  addTearDown(api.close);
  addTearDown(theme.dispose);
  await tester.pumpWidget(
    MaterialApp(
      home: Scaffold(
        body: SettingsScreen(
          settings: settings,
          autoGroupInferredBurstSize: null,
          apiClient: api,
          themeNotifier: theme,
          onUpdateTheme: (_) {},
          closeBehavior: 'ask',
          onCloseBehaviorChanged: (_) {},
          onSaveSettings: (_) async {},
          onCheckForUpdates:
              ({required channel, required downloadSource}) async {},
          onShowMessage: (_) {},
          backendReady: false,
        ),
      ),
    ),
  );
  await tester.pump();
  return api;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('settings response parses acceleration and probe fields', () {
    final settings = NeriSettings.fromJson(<String, dynamic>{
      'nvidia_gpu_available': true,
      'tensorrt_available': true,
      'tensorrt_encoder_available': true,
      'tensorrt_model_path': ' res/model/detect/larch.pt ',
      'available_classification_models': <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'TGEF',
          'path': 'res/model/cls/tgef.neri.json',
          'kind': 'cls',
          'backend': 'dinov3',
          'encoder_backend': 'pytorch',
          'inference_recipe': 'tgef',
          'tensorrt_encoder_compatible': true,
        },
      ],
      'settings': <String, dynamic>{},
    });

    expect(modelAccelerationModeFromSettings(settings), modelAccelerationAuto);
    expect(settings.nvidiaGpuAvailable, isTrue);
    expect(settings.tensorrtAvailable, isTrue);
    expect(settings.tensorrtEncoderAvailable, isTrue);
    expect(settings.tensorrtModelPath, 'res/model/detect/larch.pt');
    expect(
      settings.availableClassificationModels.single.tensorrtEncoderCompatible,
      isTrue,
    );
    final copied = settings.copyWith(
      tensorrtModelPath: null,
      settings: const <String, dynamic>{'model_acceleration': 'pytorch'},
    );
    expect(copied.tensorrtModelPath, isNull);
    expect(copied.tensorrtEncoderAvailable, isTrue);
    expect(
      copied.availableClassificationModels.single.tensorrtEncoderCompatible,
      isTrue,
    );
    expect(
      settings.copyWith(tensorrtEncoderAvailable: false)
          .tensorrtEncoderAvailable,
      isFalse,
    );
  });

  test(
    'classification encoder uses TensorRT only for compatible models in auto or TensorRT mode',
    () {
      const gpuTgef = ModelInfo(
        name: 'TGEF',
        path: 'res/model/cls/tgef.neri.json',
        kind: 'cls',
        backend: 'dinov3',
        encoderBackend: 'pytorch',
        inferenceRecipe: 'tgef',
        tensorrtEncoderCompatible: true,
      );
      const incompatible = ModelInfo(
        name: 'TGEF-old',
        path: 'res/model/cls/tgef-old.neri.json',
        kind: 'cls',
        backend: 'dinov3',
        encoderBackend: 'pytorch',
        inferenceRecipe: 'tgef',
      );
      const lite = ModelInfo(
        name: 'TGEF-LiteRT',
        path: 'res/model/cls/tgef-lite.tflite',
        kind: 'cls',
        backend: 'dinov3',
        encoderBackend: 'litert',
        inferenceRecipe: 'tgef',
        tensorrtEncoderCompatible: true,
      );
      final settings = _settings(
        classificationModels: const <ModelInfo>[gpuTgef, incompatible, lite],
        nvidiaGpuAvailable: true,
        tensorrtEncoderAvailable: true,
      );

      expect(
        classificationEncoderBackend(
          settings: settings,
          model: gpuTgef,
          configuredMode: modelAccelerationAuto,
        ),
        'tensorrt',
      );
      expect(
        classificationEncoderBackend(
          settings: settings,
          model: gpuTgef,
          configuredMode: modelAccelerationTensorrtFp16,
        ),
        'tensorrt',
      );
      expect(
        classificationEncoderBackend(
          settings: settings,
          model: gpuTgef,
          configuredMode: modelAccelerationPytorch,
        ),
        'pytorch',
      );
      expect(
        classificationEncoderBackend(
          settings: settings,
          model: gpuTgef,
          configuredMode: modelAccelerationLitert,
        ),
        'pytorch',
      );
      expect(
        classificationEncoderBackend(
          settings: settings,
          model: incompatible,
          configuredMode: modelAccelerationAuto,
        ),
        'pytorch',
      );
      expect(
        classificationEncoderBackend(
          settings: settings,
          model: lite,
          configuredMode: modelAccelerationAuto,
        ),
        'litert',
      );
      expect(
        classificationEncoderBackend(
          settings: settings.copyWith(tensorrtEncoderAvailable: false),
          model: gpuTgef,
          configuredMode: modelAccelerationAuto,
        ),
        'pytorch',
      );
    },
  );

  test('TensorRT encoder availability does not enable detector TensorRT', () {
    final settings = _settings(
      gpuAvailable: true,
      nvidiaGpuAvailable: true,
      tensorrtEncoderAvailable: true,
    );
    final tensorRt = modelAccelerationOptions(settings).singleWhere(
      (option) => option.value == modelAccelerationTensorrtFp16,
    );

    expect(tensorRt.enabled, isFalse);
    expect(tensorRt.unavailableReason, '缺少匹配的 Larch 引擎');
  });

  test('auto selects Larch TensorRT unless detection is explicitly disabled', () {
    const pytorchModel = ModelInfo(
      name: 'yolo.pt',
      path: 'res/model/detect/yolo.pt',
    );
    final settings = _settings(
      models: const <ModelInfo>[pytorchModel],
      settings: const <String, dynamic>{
        modelAccelerationSettingKey: modelAccelerationAuto,
      },
      nvidiaGpuAvailable: true,
      tensorrtAvailable: true,
      tensorrtModelPath: 'res/model/detect/larch.pt',
    );

    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: pytorchModel.path,
        requestedMode: modelAccelerationAuto,
      ),
      'res/model/detect/larch.pt',
    );
    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: '',
        requestedMode: modelAccelerationAuto,
      ),
      isEmpty,
    );

    final preview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: modelAccelerationAuto,
      selectedModelPath: pytorchModel.path,
    );
    expect(preview.tensorRtActive, isTrue);
    expect(preview.effectiveBackend, 'tensorrt');
    expect(preview.modelPath, 'res/model/detect/larch.pt');
    expect(preview.statusText, contains('TensorRT FP16'));
    expect(preview.statusText, contains('640'));
    expect(preview.statusText, isNot(contains('tensorrt（')));
  });

  test('auto keeps the selected model when TensorRT is unavailable', () {
    const pytorchModel = ModelInfo(
      name: 'yolo.pt',
      path: 'res/model/detect/yolo.pt',
    );
    final settings = _settings(
      models: const <ModelInfo>[pytorchModel],
      nvidiaGpuAvailable: true,
    );

    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: pytorchModel.path,
        requestedMode: modelAccelerationAuto,
      ),
      pytorchModel.path,
    );
    final preview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: modelAccelerationAuto,
      selectedModelPath: pytorchModel.path,
    );
    expect(preview.tensorRtActive, isFalse);
    expect(preview.effectiveBackend, 'pytorch');
    expect(preview.statusText, '探测后端 · PyTorch · 缺少匹配的 Larch 引擎');
  });

  test('manual backends prefer same-name detectors and PyTorch can override TensorRT', () {
    const otherPytorch = ModelInfo(
      name: 'other.pt',
      path: 'res/model/detect/other.pt',
    );
    const yoloPytorch = ModelInfo(
      name: 'yolo.pt',
      path: 'res/model/detect/yolo.pt',
    );
    const otherLiteRt = ModelInfo(
      name: 'other.tflite',
      path: 'res/model/detect/other.tflite',
      backend: 'litert',
      supportsVideoAll: false,
    );
    const yoloLiteRt = ModelInfo(
      name: 'yolo.tflite',
      path: 'res/model/detect/yolo.tflite',
      backend: 'litert',
      supportsVideoAll: false,
    );
    final settings = _settings(
      models: const <ModelInfo>[
        otherPytorch,
        yoloPytorch,
        otherLiteRt,
        yoloLiteRt,
      ],
      nvidiaGpuAvailable: true,
      tensorrtAvailable: true,
      tensorrtModelPath: 'res/model/detect/larch.pt',
    );

    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: yoloPytorch.path,
        requestedMode: modelAccelerationLitert,
      ),
      yoloLiteRt.path,
    );
    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: 'res/model/detect/unmatched.pt',
        requestedMode: modelAccelerationLitert,
      ),
      otherLiteRt.path,
    );
    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: yoloLiteRt.path,
        requestedMode: modelAccelerationPytorch,
      ),
      yoloPytorch.path,
    );
    expect(
      preferredDetectionModelPath(
        settings: settings,
        currentPath: 'res/model/detect/larch.pt',
        requestedMode: modelAccelerationPytorch,
      ),
      'res/model/detect/larch.pt',
    );
  });

  test('unavailable options stay visible with specific reasons', () {
    final settings = _settings(
      gpuAvailable: true,
      pytorchAvailable: false,
      nvidiaGpuAvailable: false,
    );
    final options = modelAccelerationOptions(settings);
    final tensorRt = options.singleWhere(
      (option) => option.value == modelAccelerationTensorrtFp16,
    );
    final pytorch = options.singleWhere(
      (option) => option.value == modelAccelerationPytorch,
    );

    expect(options.first.enabled, isTrue);
    expect(tensorRt.enabled, isFalse);
    expect(tensorRt.unavailableReason, '未检测到可用 NVIDIA GPU');
    expect(tensorRt.menuLabel, contains('需 NVIDIA GPU'));
    expect(pytorch.enabled, isFalse);
    expect(pytorch.unavailableReason, 'PyTorch 依赖未安装');
  });

  test('createJob sends model_acceleration and keeps runtime overrides', () async {
    Map<String, dynamic>? captured;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        captured = jsonDecode(request.body) as Map<String, dynamic>;
        return http.Response(
          jsonEncode(<String, dynamic>{'id': 'job-1', 'state': 'queued'}),
          200,
          headers: const {'content-type': 'application/json'},
        );
      }),
    );
    addTearDown(api.close);

    await api.createJob(
      inputPaths: const <String>['one.jpg'],
      modelPath: 'res/model/detect/larch.pt',
      modelAcceleration: modelAccelerationTensorrtFp16,
      confidence: 0.25,
      iou: 0.30,
      useFp16: true,
      batchSize: 1,
      imageSize: tensorRtInputSize,
      enableDetection: true,
    );

    final options = captured?['options'] as Map<String, dynamic>;
    expect(options['model_acceleration'], modelAccelerationTensorrtFp16);
    expect(options['model_path'], 'res/model/detect/larch.pt');
    expect(options['use_fp16'], isTrue);
    expect(options['imgsz'], tensorRtInputSize);
    expect(options['batch_size'], 1);
  });

  testWidgets('settings screen previews TensorRT and locks FP16 and input size', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1400, 1100));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final settings = _settings(
      models: const <ModelInfo>[
        ModelInfo(name: 'yolo.pt', path: 'res/model/detect/yolo.pt'),
      ],
      settings: const <String, dynamic>{
        modelAccelerationSettingKey: modelAccelerationAuto,
        'selected_model': 'res/model/detect/yolo.pt',
        'use_fp16': false,
        'imgsz': 1920,
      },
      gpuAvailable: true,
      nvidiaGpuAvailable: true,
      tensorrtAvailable: true,
      tensorrtModelPath: 'res/model/detect/larch.pt',
    );
    await _pumpSettings(tester, settings);

    expect(
      find.textContaining('探测后端 · TensorRT FP16 · Larch · 输入 640'),
      findsOneWidget,
    );
    final inputSlider = tester.widget<Slider>(
      find.byWidgetPredicate(
        (widget) => widget is Slider && widget.min == 640 && widget.max == 2560,
      ),
    );
    expect(inputSlider.value, 640);
    expect(inputSlider.onChanged, isNull);
    final fp16Tile = tester.widget<SwitchListTile>(
      find.widgetWithText(SwitchListTile, '使用 FP16 加速'),
    );
    expect(fp16Tile.value, isTrue);
    expect(fp16Tile.onChanged, isNull);
  });

  testWidgets('settings screen disables FP16 for LiteRT with neutral copy', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1400, 1100));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final settings = _settings(
      models: const <ModelInfo>[
        ModelInfo(
          name: 'yolo.tflite',
          path: 'res/model/detect/yolo.tflite',
          backend: 'litert',
          supportsVideoAll: false,
        ),
      ],
      settings: const <String, dynamic>{
        modelAccelerationSettingKey: modelAccelerationAuto,
        'selected_model': 'res/model/detect/yolo.tflite',
        'use_fp16': true,
      },
      gpuAvailable: true,
      pytorchAvailable: false,
      litertAvailable: true,
    );
    await _pumpSettings(tester, settings);

    final fp16Tile = tester.widget<SwitchListTile>(
      find.widgetWithText(SwitchListTile, '使用 FP16 加速'),
    );
    expect(fp16Tile.value, isFalse);
    expect(fp16Tile.onChanged, isNull);
    expect((fp16Tile.subtitle as Text).data, 'LiteRT 探测不使用 FP16');
  });
}
