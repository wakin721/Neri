# 桌面端 P1 性能复测

另见[训练事件、桌面启动与冻结模型复测](p1-startup-events-components.md)，其中包含这三个环节的回归命令、测试范围和性能记录。

以下命令从 Neri 根目录运行，使用项目的 Python 和 Flutter 环境。合成基准把数据库和视频写在临时目录，不会读取或修改用户任务。性能数据用于比较同机同一环节。请先检查输出一致性，再比较耗时。完整耗时受文件系统、线程调度、GPU 负载和模型版本影响，不能将各环节的倍数相乘。

## 复现命令

```powershell
python -B scripts/benchmarks/benchmark_asset_cache.py --workers 4 --repeats 5
python -B scripts/benchmarks/benchmark_p1_storage.py --sizes 1000 10000 --repeats 3
python -B scripts/benchmarks/benchmark_p1_inference.py --device cuda --repeat 9
python -B scripts/benchmarks/benchmark_desktop_limits.py --boxes 100000 --repeats 3
python -B scripts/benchmarks/benchmark_desktop_limits.py --review-only --repeats 3
python -B scripts/benchmarks/benchmark_services.py --species 8 --repeats 15 --queries 100
python -B scripts/benchmarks/benchmark_litert.py --threads 4 --batch-size 4 --tails 1 3 --repeats 5
python -B scripts/benchmarks/benchmark_tracked_video.py --synthetic --classifier res/model/DINOv3/Neri-TGEF-48.neri.json --encoder-device cpu --threads 4 --repeats 3
Set-Location frontend
flutter test --no-pub benchmark/validation_pipeline_benchmark_test.dart --reporter expanded
Set-Location ..
```

- 权重基准需要可选的本地分类组件。默认读取 `res/model/cls/bundled/Neri1.2preview-litert-assets/encoder.tflite`，可用 `--model` 指定其他本地权重。Lite 便携包只内置检测器。清空进程缓存后，系统文件缓存仍可能命中。
- SQLite 撤回和反馈基准都使用 WAL、同步等级 NORMAL 和同一个 `BEGIN IMMEDIATE` 事务边界。逐条查询与生产预取查询交替执行，分别计时、计数并断言返回一致。撤回预取还检查文件路径索引。这里只统计样本查询，不计训练或磁盘同步总成本。写入基准另测每个文件检查父目录、每个目录分表落库与批写的差别。
- 相似检索基准每个模拟文件含 16 个框，向量维度 768，固定随机种子和数值库线程数。首次建库在计时前完成。启用 `psutil` 可附带测量进程工作集。服务基准使用临时 SQLite 和模拟上游，不能推算实际云盘带宽。
- `--review-only` 在临时机位库中使用合成视频记录。每种规模预热一次，计时包含选框验证、标注写入和持久化回执，随后逐项核对选中的框并撤销，要求原始 JSON 完全恢复。测试不包含视频解码与模型推理。复测旧版本时把同一份脚本放到独立导出的基线 `scripts/benchmarks/` 下运行。
- 推理基准需 PyTorch。没有 CUDA 时改用 `--device cpu`。看 `torch_boxes` 的真实张量计时，模拟对象只用来计数。PartZoom 使用随机固定权重和特征，保留几何、置信度、阈值与融合，检查类别、分数和接受结果。跟踪部分的模拟编码器只用于核对调用次数和重试行为。
- LiteRT 的尾批对照需要本地 Git 对象 `47377c91`，解码和 NMS 对照需要 `d79df7e0`。测试交替执行策略，计入下一次恢复满批的成本。可用 `--component tail` 仅测尾批。
- 视频基准需要含对应资源的本地 TGEF 清单。默认命令使用 5 帧 MJPG 和两条给定轨迹，运行真实解码和分类，跳过检测。若有现场数据，可将 `--synthetic` 换成 `--video <视频路径> --detector <本地检测器.pt>`，选择匹配的设备和分类器。查看 `lazy_vs_dual`、接受状态、显示物种及嵌入差异。仅首视图是消融对照，不宜直接用于生产。
- 单独复测读图与摘要时，运行 `python -B scripts/benchmarks/benchmark_sequence_speed.py --photos-only --baseline 0c1f0fe0 --repeats 12 --output runs/photos-nightly.json`。基线直接使用该提交的读图接口。16 张 JPEG 分别选取 0、4、16 张计算摘要，64 张 PNG 分别测零选和全选。两侧轮流先跑，计时后比对像素指纹并释放解码数组，再测另一侧。逐项核对像素和所需摘要，分别查看中位数和每轮波动。
- 历史索引、序列聚合和任务持久化可另跑 `python -B scripts/benchmarks/benchmark_sequence_speed.py --baseline e6d59cea --repeats 3 --output runs/p1-history.json`。其中 CUDA 聚合的对照为 CPU 聚合。
- Flutter 基准在测试运行器中测量。后台解码需同时看主事件循环的触发次数。组查找数据由 25,000 行、5,000 个选中组构成，测试不包含界面绘制。

## 本机复测记录

Windows 11，Python 3.13.11，PyTorch 2.14.0+cu132，NVIDIA GeForce RTX 5070 Ti，NumPy 2.2.6，LiteRT 2.3.0。Python 表中计时为中位数，单位为毫秒。各基准独立运行，数字不作为 CI 耗时门槛。

| 环节 | 规模 | 对照 | 当前 | 一致性或工作量 |
| --- | --- | ---: | ---: | --- |
| 同一权重并发校验 | 342,720,832 字节，4 路 | 174.05 | 首次 174.43，热缓存 1.11 | 完整读取 4 次 → 首次 1 次，热缓存 0 次 |
| 预览定向索引 | 单库 10,000 行 | 35.99 | 33.10 | 查询 50 → 1，返回一致 |
| 学习样本撤回预取 | 10,000 行 | 36.55 | 31.46 | 查询 10,000 → 1，命中文件路径索引 |
| 反馈预取 | 10,000 行 | 30.12 | 16.67 | 查询 10,000 → 1，返回一致 |
| 校验批量落库 | 同一目录 10,000 行 | 3,344.39 | 162.71 | 连接 3 → 1，库内结果一致 |
| CUDA 检测框取值 | 6 组，每组 256 框 | 63.90 | 1.47 | 坐标、分数和类别完全一致 |
| CUDA PartZoom | 96 组 | 11.68 | 9.75 | 完整融合和接受结果一致 |
| LiteRT 尾批 1 | 满批 4 | 补齐 241.08 | 精确 250.89 | CLS 最大绝对差为 0 |
| LiteRT 尾批 3 | 满批 4 | 补齐 374.12 | 精确 314.55 | CLS 最大绝对差为 0 |

LiteRT 计时包括从尾批切回满批。两组规模的优劣顺序不同，默认保留精确尾批，不能假定重新分配张量的成本可忽略。

相似检索的 10 万框复测中，首次查询 3,695 毫秒，其中构建 3,539 毫秒。后续三次均命中，查询中位数 160 毫秒，分数和排序与首次一致。索引估算内存 119.4 MiB，映射文件 293.0 MiB。进程峰值工作集 455.0 MiB，包含映射页、解释器和数据准备。照片压力用例共输入 80 MiB，保留最多 64 MiB，摘要相等且整文件重读 0 次。64 MiB 预算包含在途散列任务持有的源数据。超出预算时直接对刚读取的字节计算摘要，避免重读网络原图，因此个别最终未分类的照片也可能提前计算摘要。独立读图基准在整批解码后才请求摘要，实际任务在有框图片裁剪前就开始调度，可以与推理重叠。

服务模拟 8 个物种、24 个上传目标，创建请求的 SQLite 事务数为 4，目标列表整体写入 1 次，15 轮中位数为 32.15 毫秒。100 次清单请求只构建 1 次并读取 1 次模拟模型流。中断恢复、字节范围和连接关闭由服务测试另行验证。

默认 GPU 策略只会在缓存完整时延后整个纯备用批次，保留每个批次的大小和原始成员。更激进的 `lazy_retry_views=True` 会改变批次组成，需显式开启。缺少缓存时统一走一次流式解码。合成 TGEF 样本中，默认与按需策略的两条轨迹在缓存完整和空缓存时都没有接受状态或候选差异。这个样本不足以推断实际野外视频的加速幅度或准确率。

Flutter 的一次测试记录中，16,000 项 JSON 同步解码 100.65 毫秒，后台解码 98.98 毫秒，等待期间主事件循环触发 69 次。4,000 框的重复簇解析从 12.03 毫秒降至 7.98 毫秒，组选择查找从 514.95 毫秒降至 5.12 毫秒。

## 真实媒体与运行顺序

需要可选的检测权重、TGEF、对应的 PyTorch 和 LiteRT 编码器，以及项目固定的 Ultralytics 8.4.244。模型路径可通过 `--help` 中的选项指定。脚本从 Git 导出基线，每个版本使用独立进程和状态目录，在共用的隔离媒体路径上依次运行。两轮间清除生成的检测库。保持绝对路径相同是必要条件，路径会参与事件排序。脚本不向原始媒体目录写入。

```powershell
python -B scripts/benchmarks/benchmark_desktop_media.py --samples "<照片及视频目录>" --baseline-ref 0c1f0fe0 --work-root runs/media-check --threads 4 --imgsz 640 --vid-stride 3 --batch-size 1 --job-repeats 5 --replay-repeats 3 --include-job-optin --require-parity --current-first
```

去掉 `--current-first` 可反转两版执行顺序。`--require-parity` 检查每轮输入文件、默认输出、作业失败数和实际跟踪批次，并检查 CPU LiteRT 与 PyTorch 跟踪重放的默认决策。备用视图按轨迹延后属于可选对照，不计入默认结果相等断言。

默认将请求批次固定为 1，以复现逐帧结果。测量其他批次时，显存变化或重试可能改变实际批次。查看 `actual_tracking_batches` 和 `tracking_batches_comparable`。两侧实际批次不同或缺失时不报告速度比，严格校验会失败。

以下为早期测量，未记录每段视频的实际批次，仅作历史参考。下表为本机 6 张照片、2 段 MOV 的作业中位耗时，单位为秒，包含模型初始化，排除额外的单独预热任务。

| 作业 | 先跑基线，3 轮，基线 / 当前 | 先跑当前，5 轮，基线 / 当前 |
| --- | ---: | ---: |
| LiteRT 照片 | 2.061 / 2.021 | 2.025 / 2.023 |
| 混合快速 | 1.844 / 2.649 | 1.796 / 1.788 |
| 混合完整跟踪 | 5.058 / 5.260 | 4.930 / 4.967 |

所有默认作业均无失败，逐轮签名一致。首组混合快速作业差值主要来自初始化，基线约 753 毫秒，当前约 1,482 毫秒。换序复测时这一差值缩小到约 19 毫秒。两组的完整跟踪中位耗时都略高于基线。当前样本支持功能一致性检查，未证明稳定的端到端加速。

两段视频各采样 110 帧，得到 110 和 89 个跟踪框。第一段接受赤狐，第二段一条轨迹接受狍，另一条保持未知。6 张照片均判为未知，不能从这些结果推算野外准确率。按需重试选项没有改变这两段视频的接受决策或物种，但第二组 PyTorch 最大分数差约为 0.00000346。默认保留原批次组成。

## 回归检查

```powershell
python -B -m pytest -p no:cacheprovider -q
Set-Location frontend
flutter test --no-pub --exclude-tags windows-integration
flutter test --no-pub --tags windows-integration --concurrency=1
Set-Location ..
```

新增 Python 用例在 `tests/test_p1_asset_cache.py`、`tests/test_p1_storage.py` 和 `tests/test_p1_inference.py`。完整回归还覆盖原有的视频反馈、撤销、检测类别和断点恢复路径。
