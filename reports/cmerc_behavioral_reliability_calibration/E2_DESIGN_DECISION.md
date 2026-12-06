# E2 双向行为校准设计决策

`PRIMARY_MODEL=CMERC` · `Validation` · `PENDING_HUMAN_REVIEW`

Brier 和 NLL 越低越好。以下对比均为同队列的外层 OOF、同 Seed 差值。描述性稳定标准要求两项损失的平均值均下降，且各自在至少 4/5 Seed 下降。五个 Seed 共享 Dialogue，改善数用于描述复现程度。

## μ、δ、JS 和 D 的增量

| 数据集 | 队列 | 候选 − 对照 | Δ Brier | Δ NLL | 两项各自下降的 Seed 数 |
| --- | --- | --- | ---: | ---: | --- |
| IEMOCAP | common | E2 μ + δ − Logit Bias | +0.00129 | +0.00400 | 0/5、0/5 |
| IEMOCAP | common | E2 μ only − Logit Bias | +0.00046 | +0.00108 | 1/5、1/5 |
| IEMOCAP | common | E2 δ only − Logit Bias | +0.00079 | +0.00292 | 1/5、0/5 |
| IEMOCAP | common | E2 μ + δ + JS − E2 μ + δ | -0.00018 | -0.00024 | 2/5、2/5 |
| IEMOCAP | common | E2 μ + δ + D − E2 μ + δ | +0.00096 | +0.00265 | 0/5、0/5 |
| IEMOCAP | common | E2 learned weights − E2 equal weights | +0.00008 | +0.00030 | 1/5、0/5 |
| IEMOCAP | common | E2 modality-specific coefficients − E2 learned weights | +0.00037 | +0.00127 | 2/5、3/5 |
| IEMOCAP | common | E2 learned weights − E2 μ + δ | +0.00082 | +0.00212 | 1/5、1/5 |
| IEMOCAP | joint | E2 μ + δ − Logit Bias | +0.00167 | +0.00471 | 0/5、0/5 |
| IEMOCAP | joint | E2 μ only − Logit Bias | +0.00092 | +0.00207 | 0/5、0/5 |
| IEMOCAP | joint | E2 δ only − Logit Bias | +0.00082 | +0.00299 | 1/5、0/5 |
| IEMOCAP | joint | E2 μ + δ + JS − E2 μ + δ | +0.00128 | +0.00402 | 1/5、1/5 |
| IEMOCAP | joint | E2 μ + δ + D − E2 μ + δ | +0.00126 | +0.00331 | 0/5、0/5 |
| IEMOCAP | joint | E2 learned weights − E2 equal weights | -0.00060 | -0.00152 | 1/5、1/5 |
| IEMOCAP | joint | E2 modality-specific coefficients − E2 learned weights | -0.00104 | -0.00304 | 4/5、5/5 |
| IEMOCAP | joint | E2 single + joint − E2 joint only | +0.00032 | +0.00177 | 3/5、2/5 |
| IEMOCAP | joint | E2 single + joint − E2 learned weights | +0.00050 | +0.00104 | 1/5、1/5 |
| IEMOCAP | joint | E2 single + joint − E2 μ + δ | +0.00158 | +0.00373 | 1/5、1/5 |
| MELD | common | E2 μ + δ − Logit Bias | +0.00313 | +0.00757 | 2/5、2/5 |
| MELD | common | E2 μ only − Logit Bias | +0.00580 | +0.01483 | 0/5、0/5 |
| MELD | common | E2 δ only − Logit Bias | +0.00035 | +0.00057 | 3/5、3/5 |
| MELD | common | E2 μ + δ + JS − E2 μ + δ | +0.00207 | +0.00446 | 0/5、0/5 |
| MELD | common | E2 μ + δ + D − E2 μ + δ | -0.00034 | -0.00077 | 1/5、1/5 |
| MELD | common | E2 learned weights − E2 equal weights | +0.00088 | +0.00211 | 2/5、2/5 |
| MELD | common | E2 modality-specific coefficients − E2 learned weights | +0.00210 | +0.00354 | 1/5、1/5 |
| MELD | common | E2 learned weights − E2 μ + δ | +0.00308 | +0.00778 | 1/5、1/5 |
| MELD | joint | E2 μ + δ − Logit Bias | +0.00458 | +0.01121 | 0/5、0/5 |
| MELD | joint | E2 μ only − Logit Bias | +0.00407 | +0.00984 | 0/5、0/5 |
| MELD | joint | E2 δ only − Logit Bias | +0.00372 | +0.00902 | 1/5、1/5 |
| MELD | joint | E2 μ + δ + JS − E2 μ + δ | +0.00498 | +0.01287 | 0/5、0/5 |
| MELD | joint | E2 μ + δ + D − E2 μ + δ | +0.00089 | +0.00274 | 1/5、1/5 |
| MELD | joint | E2 learned weights − E2 equal weights | +0.00107 | +0.00315 | 1/5、1/5 |
| MELD | joint | E2 modality-specific coefficients − E2 learned weights | +0.00454 | +0.00951 | 0/5、0/5 |
| MELD | joint | E2 single + joint − E2 joint only | +0.00543 | +0.01386 | 0/5、0/5 |
| MELD | joint | E2 single + joint − E2 learned weights | +0.00208 | +0.00576 | 1/5、0/5 |
| MELD | joint | E2 single + joint − E2 μ + δ | +0.00414 | +0.01160 | 0/5、0/5 |

μ、δ 的成对证据来自相对 Logit Bias 的消融，JS 和 D 的增量来自相对 μ+δ 的消融。等权、学习权重、模态独立系数和单模态加联合融合的差值使用相同覆盖，可直接对照其校准收益。单个条件的行为分布见 [行为指标汇总](BEHAVIOR_INDICATOR_SUMMARY.csv)。

## 上调、下调与实际校准缺口

每个队列优先展示达到描述性稳定标准的主要双向方案，其次展示平均 Brier 最低的主要双向方案。过置信与欠置信缺口为各置信度箱中平均概率和准确率差值正、负部分各自的样本加权和。四列均以 E0 为参照。原分箱误差列固定 E0 的分箱和过置信或欠置信归类，避免调整后的重新分箱影响判断。两类原分箱误差均下降时，支持两个方向同步改善。

| 数据集 | 队列 | 审视方案 | 过置信缺口 Δ | 欠置信缺口 Δ | 原过置信箱误差 Δ | 原欠置信箱误差 Δ | 相对 Logit Bias 稳定改善 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| IEMOCAP | common | E2 equal weights | -0.03466 | +0.03075 | -0.04077 | +0.07724 | 未达到 |
| IEMOCAP | joint | E2 learned weights | -0.03449 | +0.03250 | -0.04133 | +0.07874 | 未达到 |
| MELD | common | E2 equal weights | +0.03504 | -0.13019 | +0.10903 | -0.10834 | 未达到 |
| MELD | joint | E2 joint only | +0.04092 | -0.11920 | +0.12285 | -0.11463 | 未达到 |

## 模态权重和参数

| 数据集 | 队列 | 模态 | 平均权重 | 五 Seed 均值的标准差 | Seed 内折间标准差均值 |
| --- | --- | --- | ---: | ---: | ---: |
| IEMOCAP | common | visual | 0.34070 | 0.00927 | 0.01205 |
| IEMOCAP | common | audio | 0.33454 | 0.02065 | 0.00945 |
| IEMOCAP | common | text | 0.32476 | 0.02111 | 0.00942 |
| IEMOCAP | joint | visual | 0.25968 | 0.00959 | 0.01846 |
| IEMOCAP | joint | joint | 0.24960 | 0.00507 | 0.00741 |
| IEMOCAP | joint | audio | 0.24860 | 0.02218 | 0.01472 |
| IEMOCAP | joint | text | 0.24212 | 0.02263 | 0.01317 |
| MELD | common | visual | 0.37879 | 0.15863 | 0.06314 |
| MELD | common | audio | 0.31361 | 0.40848 | 0.08089 |
| MELD | common | text | 0.30760 | 0.29141 | 0.05456 |
| MELD | joint | joint | 0.30402 | 0.17493 | 0.07119 |
| MELD | joint | text | 0.26227 | 0.20462 | 0.07623 |
| MELD | joint | visual | 0.26108 | 0.23445 | 0.07406 |
| MELD | joint | audio | 0.17263 | 0.36666 | 0.08484 |

IEMOCAP 的 L2 候选为 0.03、0.10、0.30，等权收缩系数为 0.20。MELD 的候选为 0.003、0.01、0.03，收缩系数为 0.01。两库的训练似然项均为平均 Bernoulli NLL。等权方案的模态权重按定义固定，性能稳定性应看上表学习 − 等权的逐 Seed 配对结果。学习方案的折间标准差反映模态权重对训练 Dialogue 的敏感性。权重表示给定标准化及指标系数后的聚合比例，指标系数的符号会改变各模态行为对概率的调整方向。跨库共享一组参数的可行性仍待验证。参数档案保留主条件的队列级外层折模型和辅助条件的共同队列模型。固定条件 CaliDist 与辅助单模态参数可按相同来源清单及配置复算。权重逐折行仅保留主条件共同队列和联合队列的等权、共享、独立系数和融合模型。全部已拟合模态仍有 Seed 内和五 Seed 汇总。

[全部折权重](MODALITY_WEIGHTS.csv) · [折参数](E2_PARAMETERS.json) · [完整比较](CALIBRATION_COMPARISON.csv)
