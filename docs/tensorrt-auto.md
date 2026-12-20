# Windows 本机双 TensorRT 加速

在「设置 → 环境维护」选择「自动检测」，确认安装或更新 GPU 联合模型。已有最新版的用户可选择「修复环境」。首次在兼容 NVIDIA 设备上准备引擎时，Neri 会检查依赖、按本机显卡构建并核验引擎，再重启后端。模型准备阶段可能需要几分钟。后续任务优先复用校验通过的引擎。

「探测设置 → 模型加速」决定任务使用的后端。自动检测时，Larch 负责定位动物，DINOv3 负责提取特征，两者独立判断可用性。不能使用其中一个引擎时，相应模块保留原生推理路径。手动 PyTorch 不使用 TensorRT。LiteRT 模型保持 CPU 路径。DINOv3 引擎使用 FP16 投影和前馈网络，注意力与归一化保留 FP32，输出 768 维特征，继续使用原有 TGEF 分层核验和增量学习。

## 兼容性与资源

- Windows x64 发行版内置 CPython 3.13。自动构建使用 CUDA 13 系列的 PyTorch、TensorRT 10.16.1.11 和对应架构的 NVIDIA 构建库。已配置的计算能力为 7.5、8.0、8.6、8.9、9.0、10.0、12.0。驱动、显存、算子或模型不满足要求时可能无法构建。一个型号上的验证不能保证其他型号都能成功。
- 首次准备约需额外下载 2 GB，建议在安装目录所在磁盘预留至少 4 GiB 可用空间，另需为模型包与 PyTorch 留出空间。构建在本机完成，过程不需要上传相机照片、校验数据或用户学习库。
- NVIDIA 资源来自 [TensorRT 官方 Python 软件源](https://pypi.nvidia.com/tensorrt-cu13-libs/)，绑定及 ONNX 等依赖来自 PyPI。缺少受支持的 Larch 权重时，将从 [MegaDetector v1000.0 官方发布页](https://github.com/agentmorris/MegaDetector/releases/tag/v1000.0) 获取 `md_v1000.0.0-larch.pt`（51,259,584 字节），SHA-256 为 `029b81bcbe58f22b8e86a8d47232b925409ad7b8122f4f48617a7b9d3fe2f273`。使用前请查看各供应商的许可和发布说明。
- 本机引擎目录分别为 `toolkit/video_trt`、`toolkit/dinov3_trt`。请勿安装来源不明的引擎。换卡、更新运行库或替换权重后，可重新执行「修复环境」。
- 若独立的 Larch 或 DINOv3 构建失败，请查看环境维护结果和后端维护日志。确认网络、磁盘空间、驱动和官方模型文件后重试。CPU 或 Intel XPU 用户无需安装 NVIDIA 的构建依赖。
