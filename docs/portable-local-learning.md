# 服务端模型更新与本地候选

客户端和发布工具均需支持 `candidate_memory_v1`。服务端使用已校准的干净基础模型生成发布包。模型权重包含推理所需的门限和标准化参数，包中省略校准样本。旧包沿用原发布方式。

```powershell
python -m scripts.distribution.package_dinov3_preview --manifest Neri1.3preview.neri.json --output Neri1.3preview.zip --local-candidates
python -m scripts.distribution.package_dinov3_cloud_service --output service.zip
python -m scripts.distribution.publish_dinov3_cloud --check --model Neri1.3preview.zip --model-sha256 <发布方确认的SHA256> --bundle service.zip
```

发布负责人在服务器上用同一组参数执行现有的 `--apply` 和回滚流程。首次推广先更新客户端。客户端按编码器权重及运行后端保存确认记录，模型升级、改名和重新启动都可以继续使用相同编码器的记录。新编码器拥有独立的特征空间，既有反馈保存在原空间。

本地候选只显示于服务端已拒识的目标。客户端使用原始裁切图向量和已确认样本的余弦相似度，最高相似度达到 0.80 时显示一个候选标签，并列出同标签达到该值的不同样本数。不同标签以相同最高分并列时不展示候选。0.80 是可供人工复核的显示门槛，不能解释为正确概率。用户完成复核后，客户端写入本机学习数据库。服务器模型的分类、门限和拒识结果持续由发布方的检查点决定。
