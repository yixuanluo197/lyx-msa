# LYX Audio Pilot

Canonical Validation 上独立比较 Pitch、Timbre、Noise 原始波形扰动。IEMOCAP D 与 MELD MinMax B 共用原五 Seed 的 M³Net、CMERC 和对应的冻结 E1。以音频有效性、已知标签、原始 WAV QC、情绪和 Dialogue 覆盖选样。选样先于干扰和模型推理。 [冻结协议](protocol.json) · [公开报告](../reports/audio_pilot/)

## 音频处理

- **Pitch** 使用 Praat 的 pitch-synchronous overlap-and-add，设置相对原 F0 中位数的 ±1、±2、±3 半音。共振峰、音高范围和时长参数固定为 1。正负方向独立报告。预检发现含无声段的 Praat 合成可能使用随机数，最终波形为每条话语固定同一个合成 Seed 后生成。 [Praat 随机初始化](https://praat.org/manual/Formulas_5__Mathematical_functions.html)
- **Timbre** 使用 Praat 的声道共振峰变换，目标共振峰比率为 1.05 和 1.12，音高中位数取原始值，音高范围和时长参数为 1。只有 F0 保持和共振峰移动均得到声学 QC 支持时，才送入推理。
- **Noise** 使用有记录的 PCG64 白高斯噪声。每条目标音频用同一个噪声实现，分别缩放至 30、20、10 dB。对需要留出 PCM 余量的版本记录共同增益，量化后按同增益的 Clean 参考复算实际 SNR。
- 修改发生在既有 FFmpeg 解码得到的 16 kHz 单声道 PCM。原始音轨按签名资产读取，Clean PCM 的独立副本和编辑 WAV 分别保存。QC 比较样本数、采样率、声道、削波、静音、F0、F1–F3 和输入哈希。复用签名的 OpenSMILE 前端和 Train-only Normalizer。声学 QC 用于筛查参数和明显失真，语音可辨认性和情绪标签保持由人工确认。 [Praat 语音变换](https://praat.org/manual/Sound___Pitch__Change_gender___.html)
- IEMOCAP 用 IS10 1,582 维和 Train-only Z-score，只更新目标行。MELD 用 ComParE 6,373 维、冻结 L2 的 1,611 列、Train-only MinMax 与冻结 BiGRU。每次只重新提取目标话语的声学描述符，其余描述符准确复用。然后按固定右侧 33 步填充重新编码整段 Dialogue。两库下游推理都复用原 Validation batch、Speaker、标签、文本、视觉和全部模态掩码。
- 强度比较保留实际可配对样本数，按相同话语和 Seed 做描述性统计。每种条件每话语只有一个版本，五个模型 Seed 是下游权重重复。它们与不同强度均不用于凑同一条件的 K，输出保留单次响应。

## 本地运行

用已冻结的 Torch 环境运行配对推理。波形操作使用原 Python 3.10 环境与仅装在忽略目录的 Parselmouth 0.4.7（内含 Praat 6.1.38）。用 `signal.py` 固定的 wheel SHA-256 核验下载文件，以 `pip --no-index --no-deps --target` 安装到 `audio_pilot/local/deps/`。MELD 特征复算进入已登记的 TensorFlow 2.14 CPU 环境，保持原线程和 oneDNN 参数。

所有逐话语文件位于忽略的 `audio_pilot/local/`，最终记录保留在 `local/seeded_wave/`。复算使用新的本地子目录。原签名模型及数据需要按项目冻结资产清单预先就位。

```bash
stage=audio_pilot/local/replay
report="$stage/reports"
# 分别设置 DATASET 为 IEMOCAP 与 MELD。
PYTHONPATH="$PWD/audio_pilot/local/deps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$TORCH_PYTHON" -B -m audio_pilot.assets --dataset "$DATASET" --stage "$stage" --reports "$report" --workers 4

CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$AUDIO_PYTHON" -B -m audio_pilot.features --dataset "$DATASET" --stage "$stage" --reports "$report"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
  "$TORCH_PYTHON" -B -m audio_pilot.infer --dataset "$DATASET" --stage "$stage" --seed "$SEED" \
  --gpu "$GPU" --gpu-uuid "$GPU_UUID"

# 20261203 必须在两个数据集通过后，再运行其余四个 Seed。
"$TORCH_PYTHON" -B -m audio_pilot.verify --stage "$stage" --reports "$report"
"$TORCH_PYTHON" -B -m audio_pilot.analysis \
  --predictions "$stage/PREDICTION_RESPONSES.jsonl" \
  --output "$report" --require-complete
```

## 双人试听审核

在本地复制每库的 `*_AUDIO_HUMAN_REVIEW.csv`。音频路径相对于本次本地运行目录。两位审核者分别听该行 Clean 和 Corrupted WAV，分别填写语音可辨认、是否新增相反情绪线索、原情绪标签是否合理和是否过度失真，注明证据。遇到截音、爆音、明显人造变声或内容难辨时，在备注写明发生位置。对照原标签和相邻语境可用于消解疑问，审核时无需看模型输出。

缺编辑 WAV 或客观 QC 未通过的行不进入模型配对，保留原 QC 原因。有可试听编辑的行等待真实听审。只有两人独立确认内容可辨、无新增反向情绪、原标签合理、失真可接受的样本才视为双审通过。原表保留，填写后的逐样本审核和数据留在本地。
