# TGEF 和 Part-Zoom 的 LiteRT 模型包

在联合模型组件中选择 CPU 运行时，下载后在分类模型下拉框选择带 LiteRT 标记的模型。没有 PyTorch 时，探测器也要选 LiteRT。相同名称的 PyTorch 和 LiteRT 分类模型可以同时显示。

## 本地学习

TGEF 支持[本地正负样本增量更新](tgef.md)。支持该功能的 TGEF 未保存设置时默认开启自动全量拟合，本地候选提示继续作为候选辅助。Part-Zoom 仍只使用本地候选。

人工确认或修改符合学习条件的照片或视频检测框后，可在设置中的「当前模型学习状态」查看进度。下次识别时，如果服务器模型拒识，系统会在本地确认样本里检索相似目标，显示符合相似度要求且没有冲突的候选。候选只供复核，不改变拒识结论、已知物种名单或服务器阈值。模型支持本地学习且提交携带 DINOv3 模型路径时，按簇、相似或范围批量确认的有效目标框会自动进入候选库。无模型路径或模型不支持时仍只保存校验。

清单用 `local_learning_mode: candidate_memory_v1` 声明本地学习能力。TGEF 支持自动全量拟合，Part-Zoom 仍使用候选提示。记录保存在设备的 `dinov3_learning.sqlite3`，独立于组件目录。本地样本不会打包上传。只要原始编码器和 LiteRT 文件的 SHA-256 均保持一致，换分类头、更新阈值或调整包内模型组合后，仍可使用同一份记录，包括待处理的更正。更换编码器或切换 PyTorch 与 LiteRT 时，原有记录保留并隔离，新版本仍能学习新样本。

## 生成 CPU 分发目录

使用包含 PyTorch、ai-edge-litert 和 flatbuffers 的导出环境。在源码根目录执行以下命令，输入为共用同一套 DINOv3 ViT-B/16 权重的原始模型清单。输出目录须尚未创建。

```powershell
$src = 'res/model/cls/user'
python scripts/distribution/package_litert_classifiers.py --output runs/cpu-release `
  "$src/Neri-TGEF-48.neri.json" `
  "$src/Neri-PartZoom-51.neri.json" `
  "$src/Neri-PartZoom-48.neri.json"
python scripts/distribution/publish_dinov3_litert_cloud.py --check --root runs/cpu-release
```

可以只提供其中一个模型。清单顺序写入 `package_inventory.json` 的 `manifests` 字段，首个模型作为组件默认项。更新时如原选中的清单仍在，保留原选择。发布前先升级客户端，旧客户端只支持单清单组件。将校验通过的完整目录交给现有 CPU 发布流程，服务端对应 `NERI_DINOV3_CPU_ROOT`。GPU 发布目录独立。

编码器输出单位长度的 CLS 向量和 14 × 14 个经过 LayerNorm 的局部向量。Part-Zoom 使用 NumPy 执行定位与五视图网络，读取按原权重名称导出的 NPZ 文件。客户端不需要 PyTorch。模型沿用原校准参数，发布新权重前应在目标数据上复核拒识边界附近的结果。
