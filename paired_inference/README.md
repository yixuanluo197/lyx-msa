# LYX 原始输入配对推理

本目录给出两库冻结特征和下游模型的配对接口，以及限定在两个 Validation 对话上的工程验收。正式模型、测试样本和指标使用原 Validation-selected 快照。

[验收报告](../reports/paired_inference_acceptance/FINAL_ACCEPTANCE.md) · [冻结 Test 表](../reports/baseline_metrics_tables/TABLES.md) · [配对输入格式](manifest.schema.json) · [合成示例](example_manifest.json)

## 数据流及边界

1. 固定输入以数据集、Dialogue ID、Utterance ID、源话语位次和模态标识。原始 Clean 及编辑文件用相对路径和 SHA-256 登记。独立环境配置解析本地根位置，实际数据路径和媒体仅保留在本地。
2. `text.py` 复用 COSMIC Fairseq 的对话内 batch、同一字典、BPE 和 RoBERTa。它以两次原始输入前向产生四层 BOS，并只接纳目标行的新向量。
3. `audio.py` 对 IEMOCAP 复用标准 IS10、签名字段和 Train-only 标准化。MELD 的 Clean 首次提取全部 6,373 维 ComParE 描述符，Corrupted 只重提取目标描述符，再按原 Utterance ID 和 33 步右侧填充重算整段对话的双向特征。
4. `visual.py` 复用视频帧、人脸识别和预训练的 DenseFace，以及 MELD 的冻结音画同步说话人筛选。用容器音轨检查隔离视觉操作。对话的非目标行复用 Clean 特征。
5. `input_files.py` 将原媒体、编辑产物、输入 QC、缺失原因和配对特征 receipt 绑定。没有可用原始观察时，记录缺失原因。两个模态有效性掩码分别存储，并与标签掩码独立。
6. `acceptance.py` 用签名冻结的 M³Net/CMERC 在原批次中替换目标对话，保留整个依赖范围。在评分前计算两侧共同可用的同一批话语。包含视觉的条件须通过目标视觉准入。被拦截条件保留到报告，已通过条件保存一份完整的配对输出及对照摘要。

## 原实验环境运行

从仓库根执行。通过环境变量为本地音频 CPU TensorFlow、下游 PyTorch CUDA 和远程 COSMIC Fairseq worker 指定实际解释器及路径。原始归档根据既有冻结 manifest 定位。文本 worker 的请求文件保存为 local/text/DATASET_request.json，供原始输入清单复核。MELD 音频使用签名的 FFmpeg/openSMILE 和 CPU 推理设置。复跑需要新的输出目录或独立工作副本。

```bash
stage=paired_inference/local
# 原资产审计生成 local/frozen_source_assets.json。
"$TORCH_PYTHON" -B -m paired_inference.audit --stage "$stage"
# 请求 JSON 的 split 固定 validation。使用预设对话和目标索引，perturbation 为 drop_last_whitespace_token。
python -m paired_inference.text submit --request "$REQUEST_JSON" --archive "$COSMIC_VALIDATION_EXPORT" \
  --output "$stage/text/$DATASET.npz" --host "$COSMIC_SSH_HOST" --remote-stage "$COSMIC_STAGE" \
  --remote-python "$COSMIC_PYTHON" --remote-pythonpath "$COSMIC_PYTHONPATH" \
  --gpu-index "$COSMIC_GPU_INDEX" --gpu-uuid "$COSMIC_GPU_UUID"

# 每个数据集设 DATASET 为 IEMOCAP 或 MELD。
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$AUDIO_PYTHON" -B -m paired_inference.audio --dataset "$DATASET" --out "$stage/av/$DATASET"
"$TORCH_PYTHON" -B -m paired_inference.visual --dataset "$DATASET" --out "$stage/av/$DATASET"
```

视觉入口在固定可用性检查失败时保留本地 QC 并以非零状态结束。MELD 独立亮度对照使用 `--brightness-control --out "$stage/av/MELD/visual_brightness"`。固定匹配器在已测对话仍拒绝目标。后续命令以亮度对照的 Clean 视觉产物运行 MELD T/A，同时记录 V/TAV 拒绝。

```bash
"$TORCH_PYTHON" -B -m paired_inference.input_files --dataset IEMOCAP
"$TORCH_PYTHON" -B -m paired_inference.input_files --dataset MELD --visual-fixture visual_brightness

# CUDA_VISIBLE_DEVICES 对应 GPU_INDEX，CUDA_DEVICE_ORDER=PCI_BUS_ID。
"$TORCH_PYTHON" -B -m paired_inference.acceptance --dataset IEMOCAP \
  --host-gpu "$GPU_INDEX" --gpu-uuid "$GPU_UUID"
"$TORCH_PYTHON" -B -m paired_inference.acceptance --dataset MELD --visual-fixture visual_brightness \
  --host-gpu "$GPU_INDEX" --gpu-uuid "$GPU_UUID"
"$TORCH_PYTHON" -B -m pytest -p no:cacheprovider paired_inference/tests
```

真实输入清单、媒体、逐话语预测及运行日志由本目录的 `local/` 隔离。发布内容包含逐 Seed 哈希、计数和精度误差，报告保留正向验收和拒绝证据。
