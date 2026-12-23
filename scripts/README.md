# Neri 脚本入口

从仓库根目录运行命令。Windows 构建、便携包内 TensorRT 引擎生成和本机连接配置仍使用原入口。其余工具按用途放在以下目录。

| 目录 | 内容 |
| --- | --- |
| `ci/` | 版本同步、Flutter 引擎修复校验、Windows 便携包任务验收 |
| `benchmarks/` | 权重、数据库、推理、视频、LiteRT 和历史序列性能复测 |
| `experiments/` | 离线协议比较、校准对照、连拍评估、实验报告 |
| `training/` | 分类头训练、模型导出、离线联合校准与拒识验证 |
| `distribution/` | 模型与云服务打包、发布工具 |
| `deploy/` | 现有安装目录更新、混合媒体与校验修复部署 |
| `verify/` | 已安装组件、模型和隐私处理验证 |
| `archive/` | 历史一次性工具，保留对应旧版本的路径与运行假设 |

原有 Python 脚本的文件名保持不变。例如 `scripts/benchmark_p1_storage.py` 现在为 `scripts/benchmarks/benchmark_p1_storage.py`，模块导入使用 `scripts.benchmarks.benchmark_p1_storage`。部署清单中的相对路径同样包含子目录。历史实验若需要特定运行快照，仍应使用该实验记录的快照。

## 常用命令

```powershell
python -B scripts/benchmarks/benchmark_p1_storage.py --sizes 1000 10000 --repeats 3
python -B scripts/benchmarks/benchmark_p1_inference.py --device cpu
python -B scripts/benchmarks/benchmark_desktop_limits.py --boxes 100000 --repeats 3
python -B scripts/benchmarks/benchmark_services.py --species 8 --queries 100
python -B scripts/distribution/package_dinov3_cloud_service.py --output runs/model-service.zip
python -B -m pytest -q tests/test_p2_shared.py tests/test_p2_vision.py tests/test_p2_backend.py
```

[完整性能复测步骤](../docs/benchmarks/p1-desktop.md) 含模型要求及结果解释。Windows 打包仍从 `scripts/prepare_windows.ps1` 和 `scripts/package_windows.ps1` 进入，生成包只包含运行时需要的构建脚本。

## 独立验收

在 Windows x64 上运行 `python -I -B scripts/ci/verify_desktop_package.py --application-root "<解包目录>/Neri" --work runs/verify-local`。工作目录必须为尚未创建的新路径。脚本还会在独立机位中构造旧版记录，验证相似检索、跨重启重试、撤销以及手动恢复的有效框是否受保护。脚本复制便携版后端和工具包，用独立状态目录、随机本机端口检查健康、版本、偏好、真实 LiteRT 作业、CSV、标注、历史恢复和重新处理。默认生成一张图片和一段视频，也可通过 `--samples` 指定带 JPEG 和 MOV 或 MP4 的本地目录，脚本仅在副本上测试。

`scripts/experiments/evaluate_burst_support_iwildcam.py` 可在干净检出中运行 `--help`。历史实验复放需要通过 `--snapshot` 指向包含原始 `TARGET_RECIPE` 的运行时快照，另用 `--source` 指向已有实验输入。未提供历史数据时不应用其他运行时替代。
