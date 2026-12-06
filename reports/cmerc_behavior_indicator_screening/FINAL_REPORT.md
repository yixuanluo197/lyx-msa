# CMERC 行为指标筛选与 E2-V1

`PRIMARY_MODEL=CMERC` · `E2_V1_ORIGINAL_LABEL_SUPERVISION` · `PENDING_HUMAN_REVIEW`

本实验估计干扰后 CMERC Top-1 与数据集原标签一致的概率。监督直接采用继承标签。Corrupted 标签保持性仍待人工审核，结果为探索性 Validation 证据。

## 样本覆盖

| 数据集 | 范围 | 条件级别 | Dialogue | 独立话语 | 话语 × 条件 | 配对 / Seed | 最大实际 K |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | single | primary | 12 | 640 | 2951 | 3052 | 6 |
| IEMOCAP | single | auxiliary | 12 | 640 | 4206 | 4206 | 1 |
| IEMOCAP | joint | primary | 12 | 211 | 844 | 844 | 1 |
| MELD | single | primary | 114 | 1064 | 3688 | 3792 | 6 |
| MELD | single | auxiliary | 114 | 1056 | 4573 | 4573 | 1 |
| MELD | joint | primary | 68 | 147 | 588 | 588 | 1 |

## 主条件表现

差值为候选 − Confidence-only Logistic。Brier 和 NLL 越低越好，± 为五 Seed 样本标准差。完整逐条件和辅助强度结果见 [指标比较](INDICATOR_COMPARISON.csv) 与 [逐 Seed 结果](PER_SEED_METRICS.csv)。

| 数据集 | 范围 | 方案 | Brier | NLL | Δ Brier | Δ NLL | Brier 改善 | NLL 改善 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | single | Raw Corrupted Confidence | 0.20803 ± 0.01568 | 0.61668 ± 0.04731 | +0.00302 | +0.01977 | 1/5 | 1/5 |
| IEMOCAP | single | Confidence-only | 0.20501 ± 0.01164 | 0.59691 ± 0.02674 | +0.00000 | +0.00000 | 0/5 | 0/5 |
| IEMOCAP | single | Confidence + JS | 0.20544 ± 0.01190 | 0.59779 ± 0.02735 | +0.00042 | +0.00087 | 2/5 | 2/5 |
| IEMOCAP | single | Confidence + D | 0.20512 ± 0.01171 | 0.59713 ± 0.02697 | +0.00010 | +0.00022 | 3/5 | 2/5 |
| IEMOCAP | single | Confidence + JS + D | 0.20515 ± 0.01203 | 0.59707 ± 0.02786 | +0.00014 | +0.00016 | 2/5 | 2/5 |
| IEMOCAP | joint | Raw Corrupted Confidence | 0.21412 ± 0.01545 | 0.62372 ± 0.04374 | -0.00231 | -0.00040 | 4/5 | 4/5 |
| IEMOCAP | joint | Confidence-only | 0.21643 ± 0.01330 | 0.62412 ± 0.02955 | +0.00000 | +0.00000 | 0/5 | 0/5 |
| IEMOCAP | joint | Confidence + JS | 0.21900 ± 0.01486 | 0.63296 ± 0.03435 | +0.00257 | +0.00885 | 1/5 | 1/5 |
| IEMOCAP | joint | Confidence + D | 0.21580 ± 0.01435 | 0.62418 ± 0.03106 | -0.00062 | +0.00006 | 2/5 | 1/5 |
| IEMOCAP | joint | Confidence + JS + D | 0.21795 ± 0.01606 | 0.63068 ± 0.03666 | +0.00152 | +0.00657 | 2/5 | 1/5 |
| MELD | single | Raw Corrupted Confidence | 0.23096 ± 0.00917 | 0.65450 ± 0.01886 | +0.02010 | +0.04198 | 0/5 | 0/5 |
| MELD | single | Confidence-only | 0.21086 ± 0.00329 | 0.61253 ± 0.00726 | +0.00000 | +0.00000 | 0/5 | 0/5 |
| MELD | single | Confidence + JS | 0.20873 ± 0.00347 | 0.60763 ± 0.00761 | -0.00213 | -0.00489 | 5/5 | 5/5 |
| MELD | single | Confidence + D | 0.21046 ± 0.00304 | 0.61169 ± 0.00661 | -0.00040 | -0.00084 | 4/5 | 4/5 |
| MELD | single | Confidence + JS + D | 0.20820 ± 0.00392 | 0.60644 ± 0.00857 | -0.00266 | -0.00609 | 5/5 | 5/5 |
| MELD | joint | Raw Corrupted Confidence | 0.23883 ± 0.00714 | 0.67096 ± 0.01491 | +0.01105 | +0.02114 | 0/5 | 0/5 |
| MELD | joint | Confidence-only | 0.22778 ± 0.00332 | 0.64982 ± 0.00809 | +0.00000 | +0.00000 | 0/5 | 0/5 |
| MELD | joint | Confidence + JS | 0.21917 ± 0.00326 | 0.63201 ± 0.00642 | -0.00861 | -0.01781 | 5/5 | 5/5 |
| MELD | joint | Confidence + D | 0.22494 ± 0.00257 | 0.64436 ± 0.00589 | -0.00284 | -0.00546 | 4/5 | 4/5 |
| MELD | joint | Confidence + JS + D | 0.21813 ± 0.00538 | 0.62982 ± 0.01107 | -0.00965 | -0.02000 | 5/5 | 4/5 |

## 条件与强度

MELD 单模态增益最明显的是形容词遮蔽。JS+D 的 Δ Brier -0.02533、Δ NLL -0.05941。单模态合计的增益不代表每种干扰均有改善。Timbre 在两个库均未显示行为指标改善。

MELD 的 TA、TV、TAV 加入 JS 后均至少在 4/5 Seed 降低两项误差。AV 的 Δ Brier +0.00103、Δ NLL +0.00425，将联合范围的总体结论应用到 AV 尚缺少证据。

辅助强度用主条件模型评价。MELD 的 JS+D 在五 Seed 均降低两项误差（Δ Brier -0.00244、Δ NLL -0.00551）。IEMOCAP 的 JS+D 平均变化较小（Δ Brier -0.00010、Δ NLL -0.00026），两指标均仅在 2/5 Seed 各自改善。

## 实验口径

两库分别以 Dialogue 分配外层 5 折，每个外层训练集再按 Dialogue 分配内层 3 折。同一库的五 Seed、全部条件和物理版本共用分组。单模态主条件和联合条件各自拟合，辅助强度仅使用对应外层的单模态主条件模型进行敏感性评价。

每话语同一固定条件下的每个有效版本权重为 1/K。各条件相加时，话语会按其有效条件数计入。Scaler 和带权 L2 Logistic 仅在该次训练折拟合，内层按加权 Binary NLL 选 C∈{0.1, 1, 10}，同分取较小 C。外层预测拼接后计算 Brier、NLL、15-bin ECE、AUROC、AUPRC 和 AURC。NLL 使用两端 1e−15 截断。AUPRC 为按召回率增量积分的 Average Precision。Risk–Coverage 以相同分数为一个接受块。ECE 对 15 个等宽区间加权，区间边界归入左侧箱，首箱包含 0。

Flip Rate、熵与 Margin 仅作描述。CaliDist μ、δ 仅在同一固定条件 K≥2 的话语上计算。不同 Seed 不是不同物理版本。

E1 仅保留独立的 [Clean-E1 基线](../clean_e1_confidence_calibration/FINAL_REPORT.md)。E2 的输入来自冻结 CMERC 的原始概率。本轮未访问 Test，未执行模型前向或重新生成任何干扰。

## 图表

[15-bin Reliability Diagram](RELIABILITY_DIAGRAM.svg) · [Risk–Coverage](RISK_COVERAGE.svg) · [训练参数](E2_V1_PARAMETERS.json) · [来源与 SHA-256](DATA_SOURCE_MANIFEST.json) · [指标保留决策](E2_DESIGN_DECISION.md)
