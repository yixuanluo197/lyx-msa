# MELD Pitch/Timbre 特征传递诊断

从 Audio Pilot 签名的实际 WAV、Clean ComParE 缓存、对话特征、预测来源和冻结模型开始。本诊断只选 MELD Canonical Validation 的 Pitch/Timbre 条件。完整对话的签名输出先复核身份和顺序，再按每个目标替换一条声学描述符。对话的其他原始描述符、标签、文本、视觉和掩码均保持。编辑后的 300 维对话输出与既有 Audio Pilot 档案逐行比较。

已有 Audio Pilot 仅储存整段 logits 的 SHA 与目标 Softmax 数组。重用其签名特征并逐个 Seed 和模型重放，得到真正的数值 logits，并用原 Softmax 核验模型和样本是否一致。CUDA 可能造成极小的浮点差异，报告明确区分预测吻合与整段 logits 哈希逐位吻合。

## 复算

需要签名的 Audio Pilot 本地资产、TensorFlow 2.14 CPU 和冻结 Torch 运行环境。使用新的忽略目录，保留既有资产。

```bash
stage=meld_audio_feature_diagnosis/local/replay
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$AUDIO_PYTHON" -B -m meld_audio_feature_diagnosis.diagnose --stage "$stage"
for seed in 20261203 20261204 20261205 20261206 20261207; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 \
    "$TORCH_PYTHON" -B -m meld_audio_feature_diagnosis.replay --stage "$stage" \
    --seed "$seed" --gpu "$GPU" --gpu-uuid "$GPU_UUID"
done
"$TORCH_PYTHON" -B -m meld_audio_feature_diagnosis.report --stage "$stage" --output "$stage/reports"
```

本地 `layer_records.jsonl` 包含各目标与对话同行的特征差值，`target_audio_descriptors.npz` 包含配对的 6,373 维向量。按 Seed 保存的 `*_replayed_predictions.jsonl` 含目标的 logits、完整 Softmax 与对齐身份。公开文件只含汇总与来源摘要。 [最终报告](../reports/meld_audio_feature_diagnosis/FINAL_DECISION.md)
