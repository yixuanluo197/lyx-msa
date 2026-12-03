# IEMOCAP 官方特征与 CMERC Table 4 复现对照

本轮恢复了发布文本四层 1024 维、音频 IS10 1582 维与视觉 DenseFace 342 维，三模态按发布话语 ID 与顺序核验。四个条件仅改变前向处理和 Train 中的未知标签口径。每组五个固定 Seed，两种方法共 40 个正式检查点。 [官方特征审计](OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md) · [前向复现](OFFICIAL_M3NET_FORWARD_RECONSTRUCTION.md)

| 方法 | 组别 | Validation W-F1（共同 646 条） | Test W-F1（共同 1622 条） | Test W-F1（发布缓存 1623 条） | 距 Table 4（缓存口径） |
| --- | --- | ---: | ---: | ---: | ---: |
| M³Net Baseline | official_cache | 69.742 ± 1.696 | 66.906 ± 0.872 | 66.870 ± 0.871 | +2.740 pp |
| M³Net Baseline | official_lyx | 70.363 ± 2.334 | 67.427 ± 1.273 | 67.376 ± 1.273 | +2.234 pp |
| M³Net Baseline | mask_cache | 68.505 ± 0.306 | 66.710 ± 1.105 | 66.675 ± 1.099 | +2.935 pp |
| M³Net Baseline | mask_lyx | 69.951 ± 0.486 | 66.326 ± 1.231 | 66.275 ± 1.231 | +3.335 pp |
| CMERC | official_cache | 68.552 ± 3.554 | 66.916 ± 1.676 | 66.877 ± 1.647 | +5.103 pp |
| CMERC | official_lyx | 69.564 ± 3.103 | 67.686 ± 1.328 | 67.634 ± 1.327 | +4.346 pp |
| CMERC | mask_cache | 68.464 ± 3.129 | 66.456 ± 2.842 | 66.418 ± 2.820 | +5.562 pp |
| CMERC | mask_lyx | 69.710 ± 3.639 | 67.086 ± 1.912 | 67.034 ± 1.910 | +4.946 pp |

表中为 Seed 均值 ± 样本标准差。差距取论文 W-F1 减当前结果。论文为 M³Net 69.61%、CMERC 71.98%。 [原文 Table 4](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5) · [全角色和分类别指标](OFFICIAL_IEMOCAP_CLASSIFICATION.csv)

## Validation 受控归因

| 对照 | 固定因素 | M³Net W-F1 差（pp） | CMERC W-F1 差（pp） | 首项较高的 Seed 数（M³Net／CMERC） |
| --- | --- | ---: | ---: | ---: |
| 官方前向 − Mask-aware | 缓存监督 | 1.237 ± 1.464 | 0.088 ± 1.122 | 4/5 ／ 4/5 |
| 官方前向 − Mask-aware | 屏蔽未知 | 0.412 ± 2.431 | -0.146 ± 2.138 | 3/5 ／ 3/5 |
| 缓存监督 − 屏蔽未知 | 官方前向 | -0.621 ± 1.662 | -1.012 ± 2.630 | 2/5 ／ 1/5 |
| 缓存监督 − 屏蔽未知 | Mask-aware | -1.446 ± 0.740 | -1.245 ± 2.113 | 0/5 ／ 1/5 |

配对差使用同一 Seed、同一问题定义及同一已知 Validation 集。官方前向与 Mask-aware 同时改变文本 Padding 和缺失视觉语义。该行估计两种行为的整体净变化。缓存监督把 Train 中的 51 条 `xxx` 视为发布缓存中的 `hap`。原始标签组只屏蔽监督，保留上下文。Validation 的 1 条 `xxx` 在所有组均排除选模分母，缓存评分单列。 [前向对照](OFFICIAL_VS_MASK_AWARE_VALIDATION.csv) · [未知标签敏感性](UNKNOWN_LABEL_SENSITIVITY.csv)

同一冻结权重上的额外右填充对照验证了输入 Padding 对预测的即时影响。完整训练中 BN 统计、双向 GRU、缺失视觉和课程会相互作用，不能用单次前向差值分摊跨论文性能差。 [Padding 诊断](PADDING_BATCH_ORDER_REPRODUCTION.md)

## 与历史结果和论文的对应关系

| 方法 | 上轮 DenseFace Test W-F1 | 本轮官方前向／历史缓存 Test W-F1 | 本轮与上轮均值差（pp） |
| --- | ---: | ---: | ---: |
| M³Net Baseline | 60.757 ± 2.267 | 66.906 ± 0.872 | +6.149 |
| CMERC | 60.370 ± 1.579 | 66.916 ± 1.676 | +6.546 |

### 发布缓存口径的逐类 Test F1

| 类别 | M³Net 本轮 | M³Net Table 4 | CMERC 本轮 | CMERC Table 4 |
| --- | ---: | ---: | ---: | ---: |
| happy | 52.869 ± 2.152 | 57.05 | 47.266 ± 8.997 | 60.73 |
| sad | 78.867 ± 3.341 | 76.70 | 77.924 ± 1.455 | 81.89 |
| neutral | 67.481 ± 1.427 | 70.55 | 68.038 ± 1.480 | 71.65 |
| angry | 64.457 ± 2.269 | 66.08 | 65.519 ± 1.527 | 69.51 |
| excited | 75.396 ± 2.216 | 77.37 | 74.293 ± 6.130 | 77.45 |
| frustrated | 58.216 ± 2.015 | 64.37 | 60.803 ± 2.274 | 67.02 |

[Table 4 原表](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5)

- 按发布缓存标签评分，本轮官方前向的 M³Net Baseline 为 66.870%，较 Table 4 低 2.740 个百分点。
- 按发布缓存标签评分，本轮官方前向的 CMERC 为 66.877%，较 Table 4 低 5.103 个百分点。

跨版本差值包含特征、发布顺序、Padding、训练遍历、原始全零视觉语义和 Seed 数变化。它不能单独估计文本或音频替换的贡献。当前资料仍未公开作者 Table 4 的实际 Validation 名单、完整执行记录及逐 Seed 权重。公开入口使用 120 个训练池对话并在训练过程中查看 Test，本轮遵守冻结 108／12／31 与独立 Validation 选模。README 给出 1475 的示例，论文完整五 Seed 未公开。本轮固定使用 20261203–20261207。Python 3.10.13、PyTorch 1.13.1+cu117 与 PyG 2.4.0 和 CMERC README 对齐。其 `torch-sparse` 版本、GPU 与扩展算子路径未完全对齐，本轮使用通过发布前向和梯度对照的张量图算子。 [上一轮 DenseFace 对照](../iemocap_denseface_reproduction/OFFICIAL_FEATURE_REPRODUCTION_COMPARISON.md) · [原始划分审计](../audits/cmerc_original_paper_split_20261128/ORIGINAL_PAPER_SPLIT_AUDIT.md)

共同 Validation 先核验，40 个选择锁 SHA-256 为 `26479d3ce420d08dcf97c07b8ee1afa7527e716d4f3eec0428627d8322761dbf`。锁定后才读取 Test 标签。本轮只发布分类评价，Test 未参与调参、特征或协议选择。
