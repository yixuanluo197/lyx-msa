# MELD 最小 L2 音频重建

原始 WAV 先由冻结的 FFmpeg 转为 16 kHz 单声道 PCM16，再用官方 openSMILE IS13 ComParE 提取 6,373 维特征。继续采用已冻结的 Canonical Train StandardScaler 和 L2-SVM 选出的 1,611 个坐标，在这些坐标上按发布 BiGRU 的结构重新拟合权重。生成的音频特征取 `utter` 层，每条话语 300 维。 [MELD 论文 §4.1](https://aclanthology.org/P19-1050.pdf#page=6) · [固定 README](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [冻结实现](minimal.py)

## 选择器与坐标

沿用已签名的 StandardScaler/L2 选择器，SHA-256 为 `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9`。既有选择器在 9,988 条有效 Canonical Train 话语上拟合，使用七个 one-vs-rest、`C=0.01` 的 L2 平方合页线性分类目标。按七个分类器的列系数 L2 范数排序选取 1,611 列，再按 ComParE 原列索引升序组织输入。Scaler、固定 `C`、计分方法、输出坐标顺序均为 LYX 已有的重建参数。公开论文和代码支持 L2 选特征，但没有公布这些具体参数或原列索引。签名核对包括训练缓存、特征头 SHA-256 及求解终态，记录的最大绝对梯度为 `2.64e-5`。本轮继续用同一选择器，因此仅为匹配发布 BiGRU 的训练语义更换配套权重。 [先前选择器证据](../audio_visual_reconstruction/MELD_SELECTOR_BiGRU_RECONSTRUCTION.md)

独立核验读取 Train 的已选 ComParE 列重新拟合 StandardScaler。导出的 1,611 个均值和标准差在 float32 下逐位相等。索引、特征名称、标准化参数和原求解收据均随报告公开。 [列名与标准化证据](evidence/minimal_selector_fit.json)

## 与历史 HDF5 对齐

| 层或参数 | 本轮实现 | 参数依据 |
| --- | --- | --- |
| 输入 | 对话内按数值 Utterance ID 排序，右侧零填充固定 33 步 | 发布 HDF5 输入签名及 `data_helpers.py` |
| 结构掩码 | Keras `Masking(0)`，两方向遇到全零步保留先前状态 | 发布 HDF5，已用原始权重重放核验 |
| 编码 | 两方向各 150 单元，`tanh`，旧式 `hard_sigmoid`，`reset_after=False`，返回全部时间步 | 发布 HDF5 |
| 训练时 dropout | GRU 输入 0.5，`implementation=1`，无 recurrent dropout | 发布 HDF5 |
| 分类头 | 按步 Dense150/ReLU、Dropout 0.1、Dense7/softmax | 发布 HDF5 |
| 优化 | Adam 0.001、β₁ 0.9、β₂ 0.999、ε `1e-7`，时间步交叉熵 | 发布 HDF5 的编译配置 |
| 训练预算和选模 | Seed 67137，每批 16 个对话，10 轮，Validation W-F1 最高且同分取最早轮 | 原 HDF5 的运行参数未留档。延续 LYX 既有固定预算 |

发布的 `baseline.py` 音频函数使用两层 BiLSTM 和 Adadelta，发布 HDF5 保存了与 300 维缓存匹配的 BiGRU。复原目标依照实际可验证的 HDF5。旧 LYX 训练按每个分组数据的最长对话动态填充，Train 最长 24 步、Validation 最长 23 步。Canonical 位置顺序与发布数值 Utterance ID 顺序在 23 个 Train 和 4 个 Validation 对话中不同。新版在送入 BiGRU 前采用发布顺序，编码后按原行索引回填 Canonical 顺序，供下游按键对齐。 [固定数据加载器](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L66-L115) · [固定音频 baseline 结构](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L83-L101) · [原始权重重放](MELD_ORIGINAL_BIGRU_REPLAY.md)

训练用 temporal weights 排除 Padding、无源和全零选后特征。历史方向层的掩码允许上下文状态经过缺失步，部署时额外将缺失话语的导出向量置零并标 `valid=false`，保留原因和所有话语。张量格式、有效位和监督掩码沿用 `82cc74a` 对齐接口。原发布 `data_emotion.p` 的类别映射与 Canonical 标签索引完全一致，依次为 neutral、surprise、fear、sadness、joy、disgust、anger。在 Keras 3 禁用 cuDNN 快速前置分支，两方向分别用原门激活计算，反向序列按时间回转，保留每个门的独立输入 dropout。 [实现](minimal.py) · [导出与原始 WAV 入口](minimal_apply.py)

新训练的交叉熵取有效话语的均值。Keras 2.2.0 的原接口在同时收到输出掩码和 temporal sample weights 时可分别归一化。HDF5 未记录当时传入的逐步权重，因此损失归一化作为 LYX 训练实现单独登记。 [Keras 2.2.0 损失包装](https://github.com/keras-team/keras/blob/2.2.0/keras/engine/training_utils.py#L349-L395)

## 实际拟合

原 MELD 音频训练服务器 `biggpu` 的健康 V100（宿主编号 7）跑完固定的 10 轮。Train 使用 1,038 个对话的 9,988 条有效音频，Validation 使用 114 个对话的 1,108 条有效音频。第 10 轮的 Validation 分类头 W-F1 为 38.34%，Accuracy 为 42.33%，Macro-F1 为 22.79%。模型以该轮权重冻结，权重 SHA-256 为 `0fc6b6d794353e3fd9ee82cfe42565f373c57f46d7588d5f10c4839c46be7ca8`。这是新音频模型自身的分类头指标，下游三模态模型使用 `utter` 300 维输出。

在独立 CPU TensorFlow 2.14 冻结推理时，前向输出的 Validation 分类头 W-F1 与拟合收据精确相等。Train `[9989,300]` 和 Validation `[1109,300]` 逐分片两次推理一致。每个角色各 1 条缺失原始音频，模型内部获得上下文状态，在导出时显式置零，保留话语位置和 `missing_audio_source`。 [权重拟合收据](evidence/minimal_fit_receipt.json) · [配套导出收据](evidence/minimal_audio_receipt.json)

| 分片 | SHA-256 |
| --- | --- |
| Train | `101a593d4ff71265c5534f80ffa868eb410f25378395a63511b275adc1156728` |
| Validation | `83ef8262974710a1348018e18e70f67be83c8ee9ac7aeb4d408a2c43adba0544` |

## 冻结媒体入口

同一 `waveform` 命令可读取 Canonical 原片段，也可接收带原始 SHA-256 和新 WAV SHA-256 的已验证覆盖清单。两条路径都获取完整对话，执行相同 33 步编码，并返回 300 维、话语身份、有效位、缺失原因和输入哈希。模型前向只使用音频、有效性和行身份。

```bash
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 \
  TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m meld_audio_official_recovery.minimal_apply waveform \
  --role validation --dialogue 1149 \
  --fit /path/to/encoder.npz --fit-sha "$MELD_ENCODER_SHA256" \
  --output /path/to/dialogue_1149.npz
```

`--media-overrides` 采用 JSON 数组，条目字段为 `dialogue_id`、`utterance_id`、`path`、`sha256` 和 `expected_original_sha256`。本轮冻结核验只处理 Train/Validation。主决策清单记录权重、输入、前端配置和输出的 SHA-256。

Train 的对话 `125` 与 Validation 的对话 `1149` 分别包含 9 条、10 条话语。在原片段和无损等价 PCM WAV 两次运行中，6,373 维描述符、整个对话的 300 维输出、有效位和缺失原因逐位相等。CLI 对哈希不符和已存在输出的请求均在写出前拒绝。原始音频、覆盖后的音频和冻结权重摘要均在收据中。 [等价 WAV 记录](evidence/minimal_wav_equivalence.json) · [冻结 CLI 验收](evidence/minimal_waveform_cli_check.json)
