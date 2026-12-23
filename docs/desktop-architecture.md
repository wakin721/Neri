# 桌面端模块与升级说明

## 运行入口

FastAPI 仍由 `system.backend.main:app` 启动。Flutter 保留 `main_window.dart`、`screens/settings_screen.dart` 和 `screens/species_validation_screen.dart` 的页面入口。拆分后的 Dart 文件通过各入口的 `part` 声明共享库内状态，页面仍负责对象生命周期和销毁。

| 需要修改的行为 | 维护位置 |
| --- | --- |
| 后端路由、设置、请求及响应结构 | `system/backend/main_core.py`、`system/backend/models.py` |
| 任务调度、执行、取消和恢复 | `system/backend/job_manager.py`、`job_state_store.py` |
| 预览、标注和导出 | `preview_service.py`、`validation_service.py`、`export_service.py` |
| 物种标签与分类清单 | `semantics.py`、`model_manifests.py`、`system/dinov3/runtime.py` |
| 图片推理 | `system/dino/image_processor.py` 协调流程，`image_backends.py` 适配 YOLO 与 LiteRT，`image_processing.py` 处理解码、裁剪和结果装配 |
| 向量与分类头 | `system/dinov3/vectors.py` 保留各配方的精度及最小范数，三个公开 Ridge 类共用评分或统计量计算逻辑 |
| Flutter 工具 | `frontend/lib/src/utils/` 下的项目根目录查找、外部打开、媒体类型与设置值读取工具 |

业务调用优先从 `system.backend.services` 访问公开服务。测试替身应替换实际调用模块中的依赖。旧的 `*_legacy.py` 与 `runtime_patches.py` 已移除。图片入口 `from system.image_processor import ImageProcessor` 和 `LiteRtImageProcessor` 仍可使用。直接访问旧实现的 `_legacy` 属性需要迁移到处理器本身。

## 行为与兼容性

- LiteRT 的静态照片已经是 RGB。视频帧保留 BGR 处理数据和独立的 RGB 裁剪源。普通框保持 10% 扩边和方形补边，紧框保持 5% 扩边。
- 整图人工确认先于检测类别归一化。跳过已标注图片时，任务结果和 CSV 均应使用已确认物种。
- 如果任务状态库无法读取，日志会注明原库与同目录的 `*.recovery.sqlite3`。后端保留损坏的原库，恢复期间的新任务写入单独的库。修复或切换原库前请先备份两份历史，系统不会自动合并它们。
- 三个 Ridge 类保留各自的公开名称与存档格式。旧类之间的具体继承关系已调整，外部调用应按实际更新策略选择头类型。仅新增物种的增量头继续拒绝对已有类的更新。
- 桌面图标统一引用 `frontend/assets/logo.png`。离线联合校准和拒识验证移到 `scripts/training/`，调用方需使用新的模块路径。
- [脚本分类与命令](../scripts/README.md) 给出了更新后的路径。部署训练服务时需同时更新 [systemd 单元和包目录](../server/training_broker/README.md)，模型分发服务使用 [独立打包脚本](../scripts/distribution/package_dinov3_cloud_service.py)。两者共用 `server/shared.py` 与 `system/transfer_policy.py`，桌面端不需要部署服务端目录。

## 验收

```powershell
python -B -m pytest -q -p no:cacheprovider
python -B tests/test_validation_cache_wiring.py
Set-Location frontend
flutter test --no-pub --exclude-tags windows-integration
flutter test --no-pub --tags windows-integration --concurrency=1
Set-Location ..
```

Python 的定向测试为 `tests/test_p2_backend.py`、`tests/test_p2_vision.py` 和 `tests/test_p2_shared.py`，Flutter 对应 `frontend/test/p2_refactor_regression_test.dart`。性能对照请参见[桌面端性能复测](benchmarks/p1-desktop.md)。
