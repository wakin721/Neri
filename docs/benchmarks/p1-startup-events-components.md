# 训练事件、桌面启动与冻结模型复测

## 如何复现

在 Neri 仓库根目录使用已准备好的项目 Python 和 Flutter 环境。下列默认基准使用临时目录和合成输入，不读取个人照片、不启动训练上传。Flutter 命令使用已有依赖。

```powershell
python -B scripts/benchmarks/benchmark_training_events.py --images 512 --repeats 5
python -B scripts/benchmarks/benchmark_frozen_component.py --rows 8192 --classes 48 --repeats 7
python -B scripts/benchmarks/benchmark_frozen_component.py --compressed --rows 4096 --repeats 3
Set-Location frontend
flutter test --no-pub --reporter expanded test/startup_io_benchmark_test.dart
Set-Location ..
```

可选的真实模型检查需要已安装 C1 或 TGEF 的组件目录。将下方路径替换为本机组件根目录。基准只读模型文件。

```powershell
python -B scripts/benchmarks/benchmark_frozen_component.py --root res/model/DINOv3 --repeats 5
```

## 训练事件

基准从仓库固定提交 `0c1f0fe0404f17124aabac5cbe384dd0edb18bd1` 读取旧解析器，需要本地具备该 Git 对象。旧版、当前批处理和逐次调用使用同一份检测库及同一目录的 JPEG。每次触发拍摄 4 张，组内相隔 5 秒，组间相隔 15 秒。每轮交替执行顺序，重建解析器测首次遍历，再用同一实例测重复遍历。计时排除数据准备与结果核对。

| 512 张照片，预热 1 轮后取 5 轮中位数 | 首次遍历 | 重复遍历 |
| --- | ---: | ---: |
| 固定提交 | 407.88 ms | 161.68 ms |
| 当前生产队列的批处理 | 200.58 ms | 156.86 ms |
| 当前逐次独立调用 | 303.79 ms | 263.28 ms |

所有路径均得到 128 个事件，逐项核对事件键一致。首次遍历的 EXIF 读取从 512 次降至 0 次，批处理执行 1 次数据库查询。批处理重复遍历不查询 SQLite，仍检查 1 次库文件版本。逐次调用保留文件和数据库变更检查，热路径开销较大。不要把批量运行的数字套用于逐次调用。

新记录只有在取时规则和完整文件身份匹配时才复用。旧记录缺少身份、同大小同修改时间的替换、无库或读库失败时回退到 EXIF。拍摄时间和文件身份仅在本地使用，不进入贡献载荷。

## Flutter 启动

测试使用临时日志目录和 SharedPreferences 测试存储，包含一次预热与 7 轮待处理报告检查。初始化后断言待处理文件尚未消费，再调用首帧后维护入口，并验证读取和清理完成。另一个用例检查 3 个并发调用方、8 次计时标记、超限日志轮转和事件循环进度。

- 3 个偏好调用方共用 1 次加载。此计数指应用层加载器调用，不等同于底层磁盘读取次数。
- 同一轮的 8 个标记合并为 1 次写入并轮转 1 次。一次测量的标记调用总计 1,477 微秒，异步落盘 6.25 毫秒，等待期间主事件循环仍运行。
- 待处理报告在延迟维护前消费 0 次，维护耗时中位数 0.69 毫秒。上述测试不测量 Windows 进程启动到首个可见帧的端到端耗时。
- 正常启动为避免主题闪烁仍异步等待一次偏好读取。崩溃报告专用窗口先取回报告。发生真实崩溃时保留同步写日志，避免进程退出时遗失异常信息。

## 冻结模型状态

合成数据固定随机种子 20261223，使用 768 维特征，数值库线程数为 1。三种模式的状态必须相同。`full` 每次完整检查，`unverified` 清掉验证记录后首次查询，`cached` 复用同一版本的验证摘要。表内文件散列均已预热，首次进程轮询另报 `first_poll_ms`。以下耗时均取中位数。

| 组件 | 完整检查 | 无验证记录 | 命中验证记录 |
| --- | ---: | ---: | ---: |
| 合成 C1，8,192 行，7 轮 | 23.07 ms | 23.49 ms | 5.82 ms |
| 合成 TGEF，8,192 行，7 轮 | 27.20 ms | 27.79 ms | 5.21 ms |
| 本机 48 类组件包，5 轮 | 35.26 ms | 34.18 ms | 12.58 ms |

本机首次轮询包含文件摘要校验，耗时 688.79 毫秒。首次验证读取约 38 MB 的参考矩阵。后续同一版本命中时，模型加载次数和矩阵解压字节数均为 0。统计 ZIP 条目解压字节数不含 SHA-256 原始文件读取和系统预读。

文件身份、模型摘要、编码器和配方参与缓存判定。首次完整校验会检查矩阵数值，包含 NaN 的自洽坏包不能进入健康列表。已验证的摘要最多缓存 16 份。显式调用 `dinov3_component_status(root=..., deep=True)` 重新验证，安装和实际推理保留完整检查。

## 回归命令

```powershell
python -B -m pytest -p no:cacheprovider -q
Set-Location frontend
flutter test --no-pub --exclude-tags windows-integration
flutter test --no-pub --tags windows-integration --concurrency=1
Set-Location ..
```

重点用例见 `tests/test_training_event_times.py`、`tests/test_frozen_component_summary.py`、`frontend/test/startup_io_test.dart` 和 `frontend/test/startup_loading_test.dart`。
