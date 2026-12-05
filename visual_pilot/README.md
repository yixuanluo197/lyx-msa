# LYX Visual Pilot

本目录从原始视频重放已冻结的说话人检测、匹配和裁剪流程，在已经对齐的 64×64 灰度人脸裁剪上进行像素干扰，并用冻结 DenseFace 重新编码。只使用 IEMOCAP D 和 MELD MinMax B 的 Canonical Validation。下游使用原 M³Net、CMERC 和五个冻结 Seed，并复用 Clean E1。 [固定协议](protocol.json) · [视觉报告](../reports/visual_pilot/) · [独立 MELD 音频诊断](../reports/meld_audio_feature_diagnosis/)

## 干扰范围

- **Face Occlusion** 在裁剪下半脸的中央鼻口区域使用固定嵌套椭圆掩码。名义 10%、20%、30% 对应 410、819、1,229 个像素。填充值 131 是两个冻结编码器均值 131.0754 的最近 uint8 值。未遮挡像素逐位保存。
- **Face Blur** 使用 σ=1、2、3 个裁剪像素的二维可分离 Gaussian，核半径为 4σ，采用镜像边界，计算后量化一次。
- 同一话语复用相同的 Clean 检测、说话人匹配、轨迹、裁剪与采样时间栅格。每帧使用相同参数，编辑后不重新运行检测或说话人匹配。这里只处理已对齐人脸裁剪的像素，没有执行视频容器编辑。
- 只替换目标话语的 342 维视觉表示。其他话语的视觉向量，以及整段对话文本、音频、标签和模态掩码保持原值。冻结模型按历史完整 Dialogue batch 前向，因此同对话其他话语的下游输出仍可随上下文变化。
- 每个精确条件每话语只有一次编辑。跨三种强度的 μ/δ 仅作为异质强度扫描的描述，原始同条件重复数 K=1。五个 Seed 是模型检查点重复。

## 复算与私有文件

为两库分别执行以下命令。环境必须可访问原冻结检测器、原始 AVI/MP4、说话人匹配资产及历史模型和特征。冻结 MELD 原始匹配由项目存档的原 OpenCV 环境执行。IEMOCAP 的冻结编码器使用签名 Titan Xp。输出写入忽略的 `visual_pilot/local/`，重跑使用新的本地子目录。

```bash
"$TORCH_PYTHON" -B -m visual_pilot.crops extract "$DATASET" --workers 6
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
  "$TORCH_PYTHON" -B -m visual_pilot.crops encode "$DATASET"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
  "$TORCH_PYTHON" -B -m visual_pilot.infer --dataset "$DATASET" --seed "$SEED" \
  --gpu "$GPU" --gpu-uuid "$GPU_UUID"

# 两库 Seed 20261203 完成后再运行其他 Seed。全部完成后再汇总。
"$TORCH_PYTHON" -B -m visual_pilot.verify
"$TORCH_PYTHON" -B -m visual_pilot.analysis \
  --predictions visual_pilot/local/PREDICTION_RESPONSES.jsonl \
  --output reports/visual_pilot --require-complete --verify-e1
```

本地为每库生成 `*_VISUAL_HUMAN_REVIEW.csv`，以其中的两个归档名和帧索引切片取出同一话语的 Clean 和编辑后裁剪。两位审核者需独立判断人脸身份是否与原说话人相符、遮挡或模糊是否合理、原情绪标签能否沿用。自动 QC 只确认重放、参数和输入一致性。原脸图、逐样本预测及审核记录留在本地。

如需快速开始双人审核，最终本地运行还保存了 `visual_pilot/local/human_review_previews/IEMOCAP/index.html` 和 `visual_pilot/local/human_review_previews/MELD/index.html`。每条话语的速览在相同的四个采样时刻展示 Clean 和六种编辑。若速览不足以判断，请核对审核表引用的完整裁剪序列及原对话语境。
