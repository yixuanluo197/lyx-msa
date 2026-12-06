# E2-V1 指标与拟合范围决策

`PRIMARY_MODEL=CMERC` · `E2_V1_ORIGINAL_LABEL_SUPERVISION` · `PENDING_HUMAN_REVIEW`

本轮使用描述性稳定判据筛选候选。Brier 和 NLL 的五 Seed 均值均须降低，并且各自至少在 4/5 个 Seed 降低。组合还须分别优于 Confidence + JS 和 Confidence + D。五 Seed 共享 Dialogue，结果不作显著性结论。

| 数据集 | 范围 | JS 相对置信度 | D 相对置信度 | 组合相对两个单指标 | 优先保留 |
| --- | --- | --- | --- | --- | --- |
| IEMOCAP | single | 未达到 | 未达到 | 未达到 | Confidence-only |
| IEMOCAP | joint | 未达到 | 未达到 | 未达到 | Confidence-only |
| MELD | single | 达到 | 达到 | 达到 | Confidence + JS + D |
| MELD | joint | 达到 | 达到 | 未达到 | Confidence + JS |

## 组合与单指标的配对差值

| 数据集 | 范围 | 对照 | 组合 Δ Brier | 组合 Δ NLL | Brier 改善 | NLL 改善 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| IEMOCAP | single | Confidence + JS | -0.00029 | -0.00071 | 4/5 | 4/5 |
| IEMOCAP | single | Confidence + D | +0.00003 | -0.00006 | 2/5 | 2/5 |
| IEMOCAP | joint | Confidence + JS | -0.00105 | -0.00228 | 4/5 | 4/5 |
| IEMOCAP | joint | Confidence + D | +0.00215 | +0.00650 | 1/5 | 1/5 |
| MELD | single | Confidence + JS | -0.00053 | -0.00119 | 4/5 | 5/5 |
| MELD | single | Confidence + D | -0.00226 | -0.00525 | 5/5 | 5/5 |
| MELD | joint | Confidence + JS | -0.00104 | -0.00219 | 2/5 | 2/5 |
| MELD | joint | Confidence + D | -0.00681 | -0.01454 | 5/5 | 5/5 |

## 单模态与联合条件是否分别拟合

在完全相同的外层评价样本上，比较单独拟合和两范围合并拟合。下面报告各范围推荐的同一输入方案。差值为分开 − 合并，负值支持分开。

| 数据集 | 范围 | 输入 | Δ Brier | Δ NLL | 判定 |
| --- | --- | --- | ---: | ---: | --- |
| IEMOCAP | single | Confidence-only | -0.00041 | -0.00101 | 支持独立拟合 |
| IEMOCAP | joint | Confidence-only | +0.00405 | +0.01027 | 独立拟合缺少稳定优势 |
| MELD | single | Confidence + JS + D | -0.00015 | -0.00035 | 支持独立拟合 |
| MELD | joint | Confidence + JS | +0.00687 | +0.01637 | 独立拟合缺少稳定优势 |

在当前数据上，分开拟合的优势集中在单模态，且均值差很小。联合范围优先保留合并拟合作为可复验候选。下表列出用相同筛选标准在合并拟合中获得的联合范围候选。

| 数据集 | 联合范围候选（合并拟合） | Brier | NLL |
| --- | --- | ---: | ---: |
| IEMOCAP | Confidence-only | 0.21238 | 0.61384 |
| MELD | Confidence + JS | 0.21231 | 0.61565 |

IEMOCAP 联合范围的 Raw 相对仅联合拟合的 Confidence-only 两项均略好（Δ Brier -0.00231、Δ NLL -0.00040）。合并拟合 Confidence-only 后，Raw 相对该基线的两项均值转为较高（Δ Brier +0.00174、Δ NLL +0.00988）。该结果对拟合数据范围敏感。

数据集及干扰范围之间的基线难度、可用话语与条件构成有差异。增量以各自范围的同样本配对为据。当前的参数是外层折模型，最终 Test 模型需要另行锁定。

[全部输入的分开与合并对照](SINGLE_VS_JOINT.csv) · [报告与评价口径](FINAL_REPORT.md)
