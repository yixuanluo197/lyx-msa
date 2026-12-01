# CMERC 和 M³Net 原论文方法级重建 V2

V2 基于 LYX `4dbf8c6`。核验按论文描述、官方加载器、发布缓存和上游资产四层进行。代码把可验证的架构与接口实现出来，并用 Canonical Train／Validation 有界样本检查数据和算子。当前没有选择生产配置，也没有全量输出。 [方法决策](FINAL_RECONSTRUCTION_DECISION.md) · [逐链对照](V1_VS_V2_COMPARISON.csv)

## 证据分歧

| 模态 | 论文方法 | 实际发布接口与上游证据 | V2 处理 |
| --- | --- | --- | --- |
| 文本 | CMERC 与 M³Net 使用情绪微调 RoBERTa-Large 的最后四层，归一化后平均 | COSMIC 缓存逐层保留 BOS，官方复现命令在后续模型选择 BatchNorm | 两套 V1 正式权重按 SHA-256 独立复制。保留四路未融合数据，实测官方下游归一化分支 |
| IEMOCAP 音频 | M³Net 补充材料写 IS13，CMERC 正文只指定 openSMILE | IS10 的 1582 维与发布接口匹配，MMGCN 上游证据支持 IS10。IS13-ComParE 现代原生维度为 6373 | 并行验证标准 IS10、兼容 IS10 与 IS13-ComParE。保留历史字段及额外处理未知的结论 |
| MELD 音频 | M³Net 补充材料写 IS10，MELD 作者资料描述 6373 维 IS13-ComParE 加 L2/SVM 选列，另有 PCA 评论 | 发布链的确切 1611 维中间缓存能由旧 BiGRU 映射到 300 维，历史原始 WAV 到 1611 维的处理尚未核实 | 复跑旧后半链。以 Train-only MinMax 加 L2 为新候选，记录精确坐标未恢复 |
| IEMOCAP 视觉 | M³Net 描述 128 个 `5×5×5` 3D 核、最大池化和激活 | 发布加载器读 342 维。更早的共享话语视觉缓存有 512 维，CMN 方法另描述 100 维，三者的历史编码器参数无可核验对应 | 原生 3D-CNN 恢复公开卷积块，主候选为 CMN 式 100 维，同时验证 512 维存档接口假设。两者权重均未正式拟合 |
| MELD 视觉 | M³Net 说明用 FER+ 预训练 DenseNet | MMIN 的 DenseFace 源码给出 BC100、增长率 12、三块及 342 通道的池化前主干 | 在 V2 实现原生 342 维预分类表示、历史 TF 权重转换和严格校验。先对初始化模型进行工程测试 |

CMERC 正文统一概括视觉特征使用预训练 DenseNet。M³Net 附录单独为 IEMOCAP 描述 3D-CNN。M³Net 与 CMERC 发布的 IEMOCAP 缓存核验为同一份 342 维文件。V2 的 IEMOCAP 视觉以用户指定的 M³Net 论文方法为目标。 [CMERC §3.2](https://doi.org/10.1145/3664647.3681515) · [M³Net 补充材料 §A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [CMERC 官方加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py) · [MELD v5 §4.1](https://arxiv.org/pdf/1810.02508v5#page=6) · [前序发布缓存同源核验](../audits/cmerc_feature_extractor_20261129/FEATURE_EXTRACTOR_SOURCE_AUDIT.md)

## 未公开参数的处理

- IEMOCAP 借用 CMN 对池化和监督视频编码的描述。16 帧、8 Hz、对话目标半栏和空间变换来自 V2 候选协议，另验证 16 Hz 短窗。100 与 512 两路宽度有各自的上游依据，M³Net 论文的真实输出层仍未知。 [IEMOCAP 视觉实现与档案证据](IEMOCAP_3DCNN_RECONSTRUCTION.md)
- MELD 以 MMIN 原生网络和可核验灰度预处理为架构依据。来自原始 MP4 的对齐、轨迹选择和逐话语平均是可审计的 V2 候选输入方案。 [MELD 视觉实现](MELD_DENSENET_RECONSTRUCTION.md)
- 音频的采样率、通道和版本采用明确的公开工具路径。IS13／IS10 列名顺序和历史 1611 坐标属于不同问题。现代配方的原生输出与已发布缓存均单独签名。 [音频重建](AUDIO_PIPELINE_V2.md)
- 候选的工程测试只检查输入、时序、重复性与输出维度。任何数据依赖拟合只能用 Train，未来正式配置只能用 Validation 选择，Test 不参与。FER+ 预训练数据若使用，需记录原始 FER+ 划分和八类标签来源。说话人留出审核区分匹配准确性和有效率。 [说话人核验](SPEAKER_MATCHING_V2.md) · [V2 配置](RECONSTRUCTION_V2_CONFIG.json)

V2 源码和报告位于当前目录，运行权重、特征和样本证据位于独立的 `features_reconstructed_v2/`。V1 完整清单、官方缓存和 Canonical Split 使用只读引用。模型的原生表示由各架构导出，新的输出维度若需要下游适配，应有单独的版本和训练证据。 [V2 SHA-256 清单](V2_ASSET_MANIFEST.json)
