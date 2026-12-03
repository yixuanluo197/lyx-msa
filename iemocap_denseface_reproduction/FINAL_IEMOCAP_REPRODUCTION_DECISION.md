# IEMOCAP 发布版 DenseFace 复现决策

已完成两个视觉条件、两个模型、三个固定 Seed 共 12 次重新训练。所有配置按 Validation 锁定。原版 342 维缓存按 ID 恢复，并用于当前 IEMOCAP 冻结文本、音频和 Canonical 协议。 [模型与覆盖对照](OFFICIAL_FEATURE_REPRODUCTION_COMPARISON.md)

| 方法 | 共同 Validation Δ W-F1（DenseFace − C100） | 原生 Test Δ W-F1（DenseFace − C100） | DenseFace 原生 Test W-F1 | 论文 Table 4 |
|---|---:|---:|---:|---:|
| M³Net Baseline | 2.965 ± 4.207 | 2.396 ± 2.156 | 60.757 ± 2.267 | 69.61 |
| CMERC | 1.265 ± 2.850 | 1.368 ± 2.164 | 60.370 ± 1.579 | 71.98 |

共同 Validation 中，M³Net Baseline 2/3 个 Seed 改善，CMERC 2/3 个 Seed 改善。原生 Test 的同 Seed CMERC−M³Net W-F1 变化在 C100 为 0.640 ± 1.178 点，在 DenseFace 为 -0.387 ± 0.717 点。论文为 +2.37 点。

两套模型均未达到 Table 4 的 W-F1。 论文值减本轮 DenseFace 均值分别为 +8.853 和 +11.610 个百分点。本轮验证的是发布视觉表示在固定 V2 协议中的效果。原始 RoBERTa 任务权重、OpenSMILE 数值来源和作者实际选模记录仍有未恢复项。

正式结果按视觉条件分别归档。共同 Validation 对照隔离了覆盖率。原生 Test 同时反映表示与覆盖差异。本轮根据预先锁定的方案报告 Test 指标，未据此选择任何视觉版本或训练超参数。 [共同 Validation 指标](C100_VS_DENSEFACE_VALIDATION.csv) · [产物 SHA-256](DENSEFACE_ARTIFACT_SHA256.json)
