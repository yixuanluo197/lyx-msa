# LYX RoBERTa 与官方文本特征对照

B 使用 LYX COSMIC RoBERTa，音频和视觉均来自 CMERC 官方缓存。IEMOCAP A 复用 `901e1dd` 同 Seed 的官方兼容检查点，并在本次全局锁定后复算分类及校准指标。MELD A 采用 XP04 的官方三模态冻结结果，Train／Validation／Test ID 与 Canonical 一致。XP04 的训练实现、外部课程难度和 Seed 与 B 有差异。

20 个 B 检查点完成 Validation 选模后锁定，锁摘要为 `b9163a61b11d9ea731ebc638ac7b11d4620db989c213880d34259102d986d4d4`。IEMOCAP A 使用历史 V100 训练产物，B 使用本地 Titan Xp。两轮 IEMOCAP A/B 的比较共享五个 Seed 和官方兼容前向。A 重放与历史 Validation/Test 的最大 W-F1 差为 0.0000 个百分点。C 复用原始 V2 的三个历史 Seed，采用原始标签屏蔽和观测掩码。其与 B 的差值反映整套输入和协议差异。

## 最终 Test Weighted-F1

| 数据集 | 模型 | A 官方三模态 | B 混合输入 | B − A | C 全重建 | B − C |
|---|---|---:|---:|---:|---:|---:|
| IEMOCAP | M³Net | 66.87 ± 0.87（n=5） | 65.99 ± 0.92（n=5） | -0.88 ± 1.05（n=5） | 58.37 ± 1.82（n=3） | +7.48 ± 1.49（n=3） |
| IEMOCAP | CMERC | 66.88 ± 1.65（n=5） | 66.80 ± 1.39（n=5） | -0.07 ± 2.04（n=5） | 59.10 ± 1.83（n=3） | +7.95 ± 1.83（n=3） |
| MELD | M³Net | 65.30 ± 0.41（n=5） | 64.78 ± 0.19（n=5） | -0.52（独立均值差） | 61.51 ± 0.23（n=3） | +3.36 ± 0.23（n=3） |
| MELD | CMERC | 65.14 ± 0.56（n=5） | 64.73 ± 0.24（n=5） | -0.41（独立均值差） | 61.59 ± 0.70（n=3） | +3.19 ± 0.44（n=3） |

均值后的波动为样本标准差。A/B 的 IEMOCAP 主表使用官方缓存标签。B/C 的差值按双方共有三个 Seed 及原始已知标签计算，IEMOCAP Test 的该比较覆盖 1,622 条话语。MELD A/B 无共同 Seed，差值仅作描述。逐类结果、Validation 指标、两种标签口径和逐 Seed 配对差见 CSV。 [分类指标](HYBRID_CLASSIFICATION_METRICS.csv) · [校准指标](HYBRID_CALIBRATION_METRICS.csv)

## 文本替换的实测影响

- **IEMOCAP。** 混合 CMERC 的 W-F1 均值与全官方 A 相差 0.07 个百分点，五个配对差的样本标准差为 2.04 个百分点。M³Net 的五个 Seed 均低于各自的 A 对照，平均低 0.88 个百分点。CMERC 的 Macro-F1 为 65.67%／65.64%（B／A），ECE 为 11.70%／14.92%。均值接近，逐 Seed 仍有波动。 [分类指标](HYBRID_CLASSIFICATION_METRICS.csv) · [校准指标](HYBRID_CALIBRATION_METRICS.csv)
- **MELD。** 混合 M³Net 和 CMERC 的 W-F1 距 XP04 历史官方特征均值分别差 0.52 和 0.41 个百分点，Macro-F1 分别低约 1.50 和 1.39 个百分点。两种模型在 B 组的五 Seed 样本标准差均低于 0.25 个百分点。由于 A 来自不同 Seed 和课程协议，MELD 的结果只支持描述性接近。 [分类指标](HYBRID_CLASSIFICATION_METRICS.csv)

## 指标与适用范围

分类指标和 ECE、MCE、AUROC、AUPRC 采用百分数。CEL 汇总五路移除后的真实类别正向置信度差，报告论文概率尺度及作者代码的 log 概率尺度。ECE 和 MCE 使用 15 个等宽分箱。AUROC 和 AUPRC 以顶类置信度给预测正确性排序。NLL 和多分类 Brier 使用全部分类概率，正确性 Brier 单列。 [指标实现](../downstream_v2/metrics.py)

LYX 文本链已有冻结权重、原句到四层 BOS 的前向流程和逐话语核验，具备在同一提取链上研究修改文本的技术条件。本轮比较仅使用干净特征，表中的干净基线差值可用于判断后续实验的起点。 [文本冻结验收](../unified_raw_feature_reconstruction/cosmic_stage1/FINAL_UNIFIED_EXTRACTOR_READINESS.md)

[IEMOCAP A 历史记录](../official_iemocap_reproduction/OFFICIAL_RUN_SHA256.json) · [MELD A 历史记录](../experiment_records/04_xp_mainline_validation/reports/XP_MAINLINE_REPRODUCTION.md) · [V2 C 历史记录](../downstream_v2/DOWNSTREAM_ARTIFACT_SHA256.json)
