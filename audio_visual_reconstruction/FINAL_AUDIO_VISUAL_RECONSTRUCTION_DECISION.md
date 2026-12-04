# LYX 音频与 DenseFace 原始特征重建决策

文本保持 `7a87f7b` 的 COSMIC Fairseq RoBERTa-Large 四层 BOS。IEMOCAP 采用加 Train-only 标准化的 IS10 和由原 AVI 生成的原生 342 维 DenseFace。MELD 保留匹配的 StandardScaler／L2 和重建 BiGRU，并沿用现有 DenseFace 说话人验证阈值。两库使用同一份可核验的 LYX FER+ 权重，按各自的媒体结构定位目标演员。

## 四条音视频链

| 数据集与模态 | 冻结路线 | 依据与剩余差异 |
| --- | --- | --- |
| IEMOCAP 音频 | 原话语 WAV → PCM16、16 kHz 单声道 → 标准 IS10 1582 → Canonical Train 逐字段 z-score | 官方发布槽位及 MMGCN 支持 IS10。M³Net 附录描述 IS13，实际发布入口读取 1582 维。原精确生产版本和历史 scaler 未公开。保留 v3.0.2 发行包及已核验字段，用原始 5,163 条 Train WAV 的描述符拟合均值和标准差。 |
| MELD 音频 | 原 MP4 音轨或话语 WAV → PCM16 → IS13 ComParE 6373 → StandardScaler／L2 1611 → 上下文 BiGRU 300 | 原论文及历史仓库支持 ComParE。论文的 L2 与作者 Issue 中的 PCA 问答均经过 Train/Validation 检验。原矩阵或选列未恢复。新 BiGRU 每方向 150 维，保留对话上下文和零遮罩语义，权重配套于这份重建选择器。 |
| IEMOCAP 视觉 | AVI → 签名话语时间窗、演员双栏定位 → YuNet 轨迹与五点对齐 → 64×64 灰度 → FER+ DenseNet-BC100 k12 → 直接接受帧 342 维均值 | MMIN 源码提供架构、灰度标准化和原生池化读出。8 FPS、面板内轨迹规则和话语平均是 LYX 重建参数。原来 C100 保留为历史比较。 |
| MELD 视觉 | MP4 → 分镜、YuNet、SFace、口动与音画证据 → 64×64 灰度 → 同一 DenseNet → 已接受帧 342 维均值 | 已恢复 MMIN 源码的 64 像素灰度、`(x−131.0754)/47.858177` 与读出。FER+ 权重由 LYX 在相同任务训练。说话人模板、阈值、采样与话语聚合属于 LYX 重建。 |

来源、配置及审查记录见 [IEMOCAP 音频](AUDIO_OFFICIAL_RECONSTRUCTION_AUDIT.md) · [MELD 音频](MELD_SELECTOR_BiGRU_RECONSTRUCTION.md) · [IEMOCAP 视觉](IEMOCAP_DENSEFACE_342_RECONSTRUCTION.md) · [MELD 视觉](MELD_DENSEFACE_342_RECONSTRUCTION.md) · [跨数据集核验](DENSEFACE_CROSS_DATASET_COMPARISON.md)。

## 选型证据

- IEMOCAP 同 Seed、同官方视觉条件下，原始标准 IS10 的 M³Net Validation W-F1 为 **55.51%**，Train-only 标准化为 **68.10%**，发布音频为 **68.51%**。647 条 Validation 的缓存对照中，标准化后平均绝对误差由 29.509 降为 0.02543，逐话语余弦中位数从 0.06036 提升至 0.99770。官方缓存的逐字段矩与旧 120 对话池标准化吻合，正式参数仅用当前 Canonical Train 计算。 [音频核验](AUDIO_OFFICIAL_RECONSTRUCTION_AUDIT.md)
- MELD 的原始 HDF5 和原配 1611 维历史缓存可重放全部 Train 和 Validation 的官方 300 维特征，最大绝对差分别为 `1.67e-6` 和 `1.40e-6`。从 WAV 恢复旧坐标仍缺原选择器。配套新 BiGRU 的 Validation 分类 W-F1 为 Standard/L2 **38.74%**、PCA **37.29%**、MinMax/L2 **36.60%**。固定 Ridge 诊断中 PCA 为 35.46%，Standard/L2 为 34.50%。生产继续采用已验证的 Standard/L2 与对应权重。 [选择器与历史重放](MELD_SELECTOR_BiGRU_RECONSTRUCTION.md)
- IEMOCAP 原 AVI 在 647 条 Validation 中生成 602 条有效 DenseFace 特征。从 590 条共同可评分视觉话语固定抽取 512 条，比对两两话语余弦相似度。新 DenseFace 与官方的 Pearson 相关为 **0.5626**，历史 C100 为 **0.2991**。新旧 342 维逐话语直接余弦中位数为 **0.3039**，两套权重生成的特征空间有明显差异。 [IEMOCAP 原 AVI 对照](IEMOCAP_DENSEFACE_342_RECONSTRUCTION.md)
- MELD Validation 历史 V2 与独立原 MP4 重跑的 1,109 个键、有效位及缺失原因完全相同，445 条有效，向量最大绝对差 `5.96e-7`。官方缓存 1,014 条非零。放宽同步阈值多接受 55 条，确认抽样一例参考点落在脸框外，复看仍是目标角色，**未证实误用其他演员**。按预定点位规则保留原阈值。目视审查由助手对盲化联系表完成，尚无独立人类双盲标注。 [覆盖与匹配审计](SPEAKER_MATCHING_AND_COVERAGE_AUDIT.md)

## 下游对照

所有组使用相同 COSMIC 文本、Canonical 话语、官方缓存训练监督、匹配可用性规则和五个配对 Seed `20261203–20261207`。A 使用发布音频及视觉，B 仅更换音频，C 仅更换视觉，D 两项均重建。各组都保留全部话语位置，并以发布和重建可用性的交集控制音频及视觉覆盖率差异。MELD 官方非零比例与重建真实覆盖的差别单独报告。A 的分数受相同掩码约束，和旧 `f880336` 历史基准采用不同的可用性条件。

每个 M³Net 和 CMERC 按 Validation W-F1 选模。CMERC 的 Train Difficulty 由同库、同组、同 Seed 的新 M³Net 最佳权重生成。IEMOCAP Validation 选模使用 646 条原始已知标签。Test 仅在所有 80 个最佳权重及验证重放核验后打开，报告按已知标签与共同有效视觉分别给出。正式全原始输入路线是 D，发布缓存组用于衡量替换造成的差异。 [预置对照协议](COMPARISON_PROTOCOL.json)

两库维持官方兼容训练的 Adam（学习率 `1e-4`，权重衰减 `3e-5`）、16 对话批次、文本四层 BN 和普通 GRU。IEMOCAP 各模型运行 80 轮，MELD 运行 40 轮。共同可用性适配对视听输入的投影和上下文传播保留无效遮罩，包含 CMERC 五种移除视图。训练前完成独立 GPU FP32 前向、反向、Adam 和 RNG 恢复检查。 [共同覆盖适配](downstream.py) · [接口连接与检查](downstream_data.py)

固定线性诊断使用 Train 拟合的同一 Ridge 配方。IEMOCAP 的 590 条共同 Validation 话语在 A/B/C/D 分别为 58.26%、58.59%、58.82%、59.12%。MELD 的 421 条共同话语分别为 61.62%、53.84%、60.80%、53.64%。线性结果用于定位可能的音视觉差异，正式多模态结果单列如下。 [IEMOCAP 四组诊断](evidence/iemocap_visual/FOUR_ARM_RIDGE_DIAGNOSTIC.json) · [MELD 四组诊断](evidence/meld_visual/FOUR_ARM_RIDGE_DIAGNOSTIC.json)

<!-- FORMAL_RESULTS_START -->
以下为五 Seed W-F1 百分比，`±` 后为样本标准差。

### Validation

| 数据集 | 模型 | 评分集合 | 话语数 | A 发布 A/V | B 重建音频 | C 重建视觉 | D 重建 A/V |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | M³Net | 已知标签 | 646 | 68.97 ± 2.16 | 69.19 ± 2.27 | 68.74 ± 2.46 | 68.95 ± 2.13 |
| IEMOCAP | M³Net | 共同有效视觉且标签已知 | 600 | 69.13 ± 2.14 | 69.33 ± 2.54 | 68.99 ± 2.50 | 69.20 ± 2.29 |
| IEMOCAP | CMERC | 已知标签 | 646 | 68.10 ± 1.88 | 67.31 ± 2.47 | 67.78 ± 2.04 | 67.96 ± 3.09 |
| IEMOCAP | CMERC | 共同有效视觉且标签已知 | 600 | 68.76 ± 2.06 | 67.89 ± 2.57 | 68.35 ± 2.16 | 68.46 ± 3.23 |
| MELD | M³Net | 已知标签 | 1109 | 64.81 ± 0.58 | 60.11 ± 0.90 | 64.77 ± 0.44 | 60.45 ± 0.94 |
| MELD | M³Net | 共同有效视觉且标签已知 | 421 | 66.52 ± 0.77 | 61.42 ± 0.64 | 66.31 ± 0.93 | 62.46 ± 0.86 |
| MELD | CMERC | 已知标签 | 1109 | 64.69 ± 0.74 | 59.73 ± 0.76 | 64.81 ± 0.60 | 59.74 ± 0.56 |
| MELD | CMERC | 共同有效视觉且标签已知 | 421 | 66.12 ± 1.26 | 60.95 ± 0.46 | 66.07 ± 0.89 | 61.18 ± 0.71 |

### 锁定后 Test

| 数据集 | 模型 | 评分集合 | 话语数 | A 发布 A/V | B 重建音频 | C 重建视觉 | D 重建 A/V |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | M³Net | 已知标签 | 1622 | 66.44 ± 1.68 | 66.06 ± 1.35 | 66.17 ± 1.35 | 66.60 ± 0.56 |
| IEMOCAP | M³Net | 共同有效视觉且标签已知 | 1457 | 66.44 ± 1.70 | 65.93 ± 1.50 | 66.36 ± 1.51 | 66.69 ± 0.90 |
| IEMOCAP | CMERC | 已知标签 | 1622 | 67.59 ± 0.69 | 66.19 ± 2.01 | 65.75 ± 2.41 | 66.00 ± 1.01 |
| IEMOCAP | CMERC | 共同有效视觉且标签已知 | 1457 | 67.56 ± 0.45 | 66.12 ± 1.81 | 65.53 ± 2.39 | 65.83 ± 1.10 |
| MELD | M³Net | 已知标签 | 2610 | 64.85 ± 0.20 | 62.30 ± 0.91 | 64.96 ± 0.46 | 62.04 ± 1.22 |
| MELD | M³Net | 共同有效视觉且标签已知 | 1008 | 61.95 ± 0.78 | 58.53 ± 0.37 | 61.80 ± 0.87 | 58.39 ± 0.89 |
| MELD | CMERC | 已知标签 | 2610 | 64.52 ± 0.37 | 62.00 ± 0.45 | 64.69 ± 0.44 | 62.01 ± 0.62 |
| MELD | CMERC | 共同有效视觉且标签已知 | 1008 | 61.43 ± 0.74 | 57.94 ± 0.56 | 61.70 ± 0.58 | 58.12 ± 0.36 |

以 Validation 全部已知标签的五 Seed 平均 W-F1 排名。
- IEMOCAP 的 M³Net 最高为 B，CMERC 最高为 A。
- MELD 的 M³Net 最高为 A，CMERC 最高为 C。

以同 Seed、同已知标签话语的发布音视频 A 组为参照，计算 Validation W-F1 的平均差（百分点）。

| 数据集 | 模型 | B−A 音频 | C−A 视觉 | D−A 音频及视觉 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | M³Net | +0.22 | -0.22 | -0.01 |
| IEMOCAP | CMERC | -0.79 | -0.32 | -0.14 |
| MELD | M³Net | -4.70 | -0.04 | -4.36 |
| MELD | CMERC | -4.97 | +0.12 | -4.95 |

六条冻结链和 18 个 Canonical 分片已通过验收。D 可用于全原始媒体研究及后续同提取器配对实验。逐 Seed 数据另给出配对差值标准差、Macro-F1、Accuracy 和校准统计。 [Validation 全量指标](AUDIO_VISUAL_VALIDATION_ABLATION.csv) · [独立 Test 结果](AUDIO_VISUAL_TEST_COMPARISON.csv) · [六链与分片清单](UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json)
<!-- FORMAL_RESULTS_END -->

## 原始输入复用

未来 Clean 和改动媒体都走同一冻结路径。对话及话语 ID、原始来源索引、时间边界、权重、预处理、有效位和缺失规则固定。替换媒体必须带原输入和新输入的 SHA-256。MELD 音频需要完整对话作 BiGRU 上下文，替换一条 WAV 时对整个对话重新前向，保留其他话语的原 WAV。无可靠人脸时保留该话语位置，记录拒绝原因和 `valid=false`。冻结权重和大体积特征、日志、预测与媒体留在项目运行目录，GitHub 保存可执行代码、哈希、审计及聚合指标。

视觉从原始视频产生的有效数按 Train／Validation／Test 顺序为 IEMOCAP `4887/5163`、`602/647`、`1459/1623`，MELD `4012/9989`、`445/1109`、`1034/2610`。两库 Test 音频从原始媒体重跑后与已签名特征逐位相等。MELD Test 视觉重跑的 ID、有效位和缺失原因逐条相等，向量最大绝对差为 `9.54e-7`。这些核验发生在 Test 标签开启之前。

四条链的可执行入口见 [IEMOCAP WAV](iemocap_audio.py) · [MELD WAV](meld_audio_apply.py) · [IEMOCAP AVI](iemocap_visual.py) · [MELD MP4](meld_visual.py)。
