# CMERC 双向分段行为校准：Validation 验证与一次性探索性 Test

**EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM**

正式审核状态仍为 `PENDING_HUMAN_REVIEW`。本轮使用尚未人工审核的技术有效干扰资产，结果不能作为正式标签保持性或最终效果声明。

## 研究问题与冻结结果

### IEMOCAP

相对同公式、同路由 Piecewise Bias-only，满足双均值下降且各至少 4/5 Seed 改善的行为方案：无。
最终冻结 **D_mu**；Validation 已验证稳定增量：否。
这是按预先约定保留的 D+μ 探索性候选，不代表已筛选出有效方法。

- Piecewise D_only 相对相同行为列的 Logit：ΔBrier -0.002848，ΔNLL -0.011958；改善 Seed 4/5、4/5，达到描述性标准。
- Piecewise mu_only 相对相同行为列的 Logit：ΔBrier -0.003358，ΔNLL -0.013120；改善 Seed 5/5、5/5，达到描述性标准。
- Piecewise D_mu 相对相同行为列的 Logit：ΔBrier -0.003418，ΔNLL -0.012758；改善 Seed 5/5、5/5，达到描述性标准。
- D+μ 相对 D_only 的同队列 Validation 配对：ΔBrier -0.000189、ΔNLL -0.000435；分别 3/5、3/5 Seed 改善。
- D+μ 相对 mu_only 的同队列 Validation 配对：ΔBrier 0.000797、ΔNLL 0.002318；分别 1/5、1/5 Seed 改善。

冻结 L2（Seed 顺序）：20261203=0.1；20261204=0.03；20261205=0.3；20261206=0.3；20261207=0.3。

### MELD

相对同公式、同路由 Piecewise Bias-only，满足双均值下降且各至少 4/5 Seed 改善的行为方案：无。
最终冻结 **D_mu**；Validation 已验证稳定增量：否。
这是按预先约定保留的 D+μ 探索性候选，不代表已筛选出有效方法。

- Piecewise D_only 相对相同行为列的 Logit：ΔBrier 0.001873，ΔNLL 0.004065；改善 Seed 0/5、0/5，未达到描述性标准。
- Piecewise mu_only 相对相同行为列的 Logit：ΔBrier 0.001837，ΔNLL 0.003972；改善 Seed 0/5、0/5，未达到描述性标准。
- Piecewise D_mu 相对相同行为列的 Logit：ΔBrier 0.001807，ΔNLL 0.003880；改善 Seed 0/5、0/5，未达到描述性标准。
- D+μ 相对 D_only 的同队列 Validation 配对：ΔBrier 0.000146、ΔNLL 0.000553；分别 3/5、3/5 Seed 改善。
- D+μ 相对 mu_only 的同队列 Validation 配对：ΔBrier -0.000287、ΔNLL -0.000724；分别 2/5、3/5 Seed 改善。

冻结 L2（Seed 顺序）：20261203=0.03；20261204=0.03；20261205=0.03；20261206=0.03；20261207=0.03。

## 公式、数据与验证协议

只使用 D_T、μ_T、D_A、μ_A、D_V、μ_V。D_pred=C0−mean(q[Clean Top-1])；μ=mean[1(argmax q≠Clean Top-1)×max(q)]。二者定义不同。先在固定条件内聚合真实物理版本，再等权聚合模态实际存在的主条件，不混合其它强度。

λ=Σm_jw_jz_j，s=sigmoid(λ−α)，β固定1。s≤0.5 时 C_E2=2sC0；s>0.5 时 C_E2=C0+(1−C0)(2s−1)。不对 C0 做 Logit 变换，不增加模态权重或归一化分母。所有选中指标均无效时精确复制原始 C0，不经过 Sigmoid 或 α。

s=0.5 处连续且一般不可微。优化器明确处理左右导数、identity/bias 折点候选及必要的非光滑细化；不是把折点当成普通光滑点。只学习 α 与所选行为系数，标准化仅拟合训练折有效观测。缺失值保留 NaN 与显式 mask；掩码项的零贡献不冒充有效零观测。

冻结 CMERC、两库、原五 Seed。Validation 外层 Leave-One-Dialogue-Out，内层3-Fold Dialogue，原数据集 L2 候选与 Binary Brier+L2 保持不变。所有方案使用同一 Dialogue 分组和同路由 Bias 对照。Text、Audio、Visual 独立干扰；Visual 只用 V0，本轮不扩大覆盖率、不训练 CMERC。E1 仅作独立对照，禁止进入 E2 特征、拟合或预测。

主方案预设为 D+μ；按 Validation 增益规则允许简化，多个合格方案按平均 Brier 与预设接近阈值选择更简单者。全部不合格时仍将预设 D+μ带入探索性 Test。完整 Validation 拟合的权重、α、标准化、正则、条件、可用性及回退规则均在打开本轮 E2 Test 资产前冻结。Test 的五个模型预测封存后才读取标签评价，没有按 Test 结果重新选择、调参或改变干扰强度。

IEMOCAP Canonical Validation 的1条未知原标签话语保留在可用性清单，但不能虚构正确性；指标以完整可评价集合为分母。Test 的 Canonical、未知标签与有效子集分母分别报告。

## Validation：全部配对结果

负 Δ 表示方案优于匹配对照；均值±五 Seed 样本标准差，不是标准误。

### IEMOCAP：完整 Validation

| 方法 | n | Brier | NLL | ΔBrier vs Bias | ΔNLL vs Bias | Seed改善 B/N |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 646 | 0.209340 ± 0.016097 | 0.619545 ± 0.050121 | 0.004281 | 0.023624 | 2/5 · 2/5 |
| E1_existing_OOF | 646 | 0.205804 ± 0.010270 | 0.599225 ± 0.023433 | 0.000745 | 0.003304 | 1/5 · 2/5 |
| Logit_Bias | 646 | 0.208024 ± 0.011633 | 0.608287 ± 0.032165 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Logit_D_mu | 646 | 0.209660 ± 0.013880 | 0.611862 ± 0.037063 | 0.001635 | 0.003576 | 1/5 · 1/5 |
| Logit_D_only | 646 | 0.209279 ± 0.014063 | 0.611498 ± 0.037705 | 0.001255 | 0.003211 | 1/5 · 1/5 |
| Logit_mu_only | 646 | 0.208802 ± 0.011994 | 0.609906 ± 0.033531 | 0.000778 | 0.001619 | 0/5 · 1/5 |
| Piecewise_Bias | 646 | 0.205059 ± 0.009817 | 0.595921 ± 0.024091 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Piecewise_D_mu | 646 | 0.206241 ± 0.012177 | 0.599104 ± 0.029536 | 0.001182 | 0.003183 | 2/5 · 2/5 |
| Piecewise_D_only | 646 | 0.206431 ± 0.012777 | 0.599539 ± 0.030852 | 0.001372 | 0.003618 | 1/5 · 1/5 |
| Piecewise_mu_only | 646 | 0.205444 ± 0.009985 | 0.596785 ± 0.024442 | 0.000385 | 0.000864 | 1/5 · 1/5 |
### IEMOCAP：同有效队列

| 方法 | n | Brier | NLL | ΔBrier vs Bias | ΔNLL vs Bias | Seed改善 B/N |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 640 | 0.208288 ± 0.016029 | 0.616697 ± 0.048610 | 0.004321 | 0.023845 | 2/5 · 2/5 |
| E1_existing_OOF | 640 | 0.204953 ± 0.010611 | 0.597378 ± 0.024180 | 0.000986 | 0.004527 | 1/5 · 1/5 |
| Logit_Bias | 640 | 0.206960 ± 0.011611 | 0.605332 ± 0.030754 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Logit_D_mu | 640 | 0.208610 ± 0.013877 | 0.608941 ± 0.035936 | 0.001651 | 0.003609 | 1/5 · 1/5 |
| Logit_D_only | 640 | 0.208226 ± 0.014124 | 0.608573 ± 0.036689 | 0.001266 | 0.003241 | 1/5 · 1/5 |
| Logit_mu_only | 640 | 0.207745 ± 0.011877 | 0.606967 ± 0.031903 | 0.000785 | 0.001634 | 0/5 · 1/5 |
| Piecewise_Bias | 640 | 0.203967 ± 0.010002 | 0.592851 ± 0.024169 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Piecewise_D_mu | 640 | 0.205160 ± 0.012286 | 0.596063 ± 0.029442 | 0.001193 | 0.003212 | 2/5 · 2/5 |
| Piecewise_D_only | 640 | 0.205351 ± 0.013007 | 0.596503 ± 0.031090 | 0.001385 | 0.003652 | 1/5 · 1/5 |
| Piecewise_mu_only | 640 | 0.204356 ± 0.010086 | 0.593723 ± 0.024282 | 0.000389 | 0.000872 | 1/5 · 1/5 |
### MELD：完整 Validation

| 方法 | n | Brier | NLL | ΔBrier vs Bias | ΔNLL vs Bias | Seed改善 B/N |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1109 | 0.227445 ± 0.010303 | 0.646970 ± 0.021523 | 0.019553 | 0.042193 | 0/5 · 0/5 |
| E1_existing_OOF | 1109 | 0.205724 ± 0.004210 | 0.599537 ± 0.009264 | -0.002167 | -0.005240 | 5/5 · 5/5 |
| Logit_Bias | 1109 | 0.205962 ± 0.004425 | 0.600568 ± 0.009527 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Logit_D_mu | 1109 | 0.205829 ± 0.004949 | 0.600622 ± 0.010982 | -0.000133 | 0.000054 | 3/5 · 3/5 |
| Logit_D_only | 1109 | 0.205617 ± 0.005223 | 0.599884 ± 0.011424 | -0.000345 | -0.000684 | 3/5 · 3/5 |
| Logit_mu_only | 1109 | 0.206086 ± 0.004190 | 0.601255 ± 0.009221 | 0.000124 | 0.000687 | 2/5 · 2/5 |
| Piecewise_Bias | 1109 | 0.207892 ± 0.004679 | 0.604777 ± 0.010039 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Piecewise_D_mu | 1109 | 0.207636 ± 0.005256 | 0.604502 ± 0.011517 | -0.000256 | -0.000275 | 4/5 · 3/5 |
| Piecewise_D_only | 1109 | 0.207490 ± 0.005641 | 0.603949 ± 0.012203 | -0.000402 | -0.000828 | 2/5 · 2/5 |
| Piecewise_mu_only | 1109 | 0.207923 ± 0.004313 | 0.605226 ± 0.009411 | 0.000032 | 0.000449 | 2/5 · 2/5 |
### MELD：同有效队列

| 方法 | n | Brier | NLL | ΔBrier vs Bias | ΔNLL vs Bias | Seed改善 B/N |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1064 | 0.229343 ± 0.009758 | 0.650986 ± 0.020299 | 0.020380 | 0.043978 | 0/5 · 0/5 |
| E1_existing_OOF | 1064 | 0.207230 ± 0.003763 | 0.602981 ± 0.008246 | -0.001733 | -0.004027 | 5/5 · 5/5 |
| Logit_Bias | 1064 | 0.206952 ± 0.003574 | 0.602620 ± 0.007595 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Logit_D_mu | 1064 | 0.206813 ± 0.004032 | 0.602677 ± 0.008994 | -0.000139 | 0.000057 | 3/5 · 3/5 |
| Logit_D_only | 1064 | 0.206592 ± 0.004373 | 0.601908 ± 0.009535 | -0.000360 | -0.000713 | 3/5 · 3/5 |
| Logit_mu_only | 1064 | 0.207081 ± 0.003245 | 0.603336 ± 0.007172 | 0.000130 | 0.000716 | 2/5 · 2/5 |
| Piecewise_Bias | 1064 | 0.208963 ± 0.003852 | 0.607008 ± 0.008198 | 0.000000 | 0.000000 | 0/5 · 0/5 |
| Piecewise_D_mu | 1064 | 0.208696 ± 0.004370 | 0.606721 ± 0.009595 | -0.000266 | -0.000287 | 4/5 · 3/5 |
| Piecewise_D_only | 1064 | 0.208544 ± 0.004821 | 0.606145 ± 0.010400 | -0.000419 | -0.000863 | 2/5 · 2/5 |
| Piecewise_mu_only | 1064 | 0.208996 ± 0.003379 | 0.607476 ± 0.007392 | 0.000033 | 0.000468 | 2/5 · 2/5 |

## 一次性探索性 Test

以下完整 Test 和有效子集均在参数/预测封存后评价。ECE15、AUROC、AUPRC 与每个 Seed 均公开；AUROC/AUPRC 的正类为 Clean Top-1 正确。缺少必要类别或空子集时保留不可估计值，不补零。

### IEMOCAP：完整 Test

| 方法 | n | Brier | NLL | ECE15 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1622 | 0.221927 ± 0.011189 | 0.690075 ± 0.054172 | 0.133518 ± 0.027348 | 0.693798 ± 0.014997 | 0.819128 ± 0.014935 |
| E1 | 1622 | 0.208532 ± 0.004430 | 0.604227 ± 0.010273 | 0.071682 ± 0.016073 | 0.693798 ± 0.014997 | 0.819128 ± 0.014935 |
| Piecewise_Bias | 1622 | 0.208249 ± 0.007221 | 0.608179 ± 0.022709 | 0.072414 ± 0.025899 | 0.693893 ± 0.015051 | 0.818660 ± 0.015647 |
| Logit_E2 | 1622 | 0.214881 ± 0.007863 | 0.658459 ± 0.035474 | 0.113363 ± 0.011613 | 0.695560 ± 0.014845 | 0.819899 ± 0.016402 |
| Piecewise_E2 | 1622 | 0.207948 ± 0.006404 | 0.606369 ± 0.018212 | 0.077770 ± 0.016832 | 0.694186 ± 0.014671 | 0.818167 ± 0.018407 |

| 最终 Piecewise E2 相对 | ΔBrier | ΔNLL | 改善 Seed B/N |
|---|---:|---:|---:|
| E0 | -0.013978 | -0.083706 | 5/5 · 5/5 |
| E1 | -0.000584 | 0.002143 | 2/5 · 2/5 |
| Piecewise_Bias | -0.000301 | -0.001810 | 2/5 · 2/5 |
| Logit_E2 | -0.006933 | -0.052090 | 5/5 · 5/5 |

| Canonical话语 | 可评价话语 | 技术有效Canonical | 未知标签 | 上调比例 | 下调比例 | 原值比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 1623 | 1622 | 1618 | 1 | 0.175478 | 0.821442 | 0.003081 |
### IEMOCAP：有效子集

| 方法 | n | Brier | NLL | ECE15 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1617 | 0.222036 ± 0.011096 | 0.690507 ± 0.054014 | 0.133755 ± 0.027357 | 0.693795 ± 0.015150 | 0.819172 ± 0.014882 |
| E1 | 1617 | 0.208570 ± 0.004326 | 0.604311 ± 0.010060 | 0.072033 ± 0.015806 | 0.693795 ± 0.015150 | 0.819172 ± 0.014882 |
| Piecewise_Bias | 1617 | 0.208316 ± 0.007137 | 0.608357 ± 0.022595 | 0.072453 ± 0.026045 | 0.693795 ± 0.015150 | 0.819172 ± 0.014882 |
| Logit_E2 | 1617 | 0.214969 ± 0.007735 | 0.658793 ± 0.035187 | 0.113680 ± 0.011210 | 0.695479 ± 0.014840 | 0.819897 ± 0.016387 |
| Piecewise_E2 | 1617 | 0.208014 ± 0.006278 | 0.606542 ± 0.017979 | 0.077813 ± 0.016670 | 0.694097 ± 0.014490 | 0.818735 ± 0.017240 |

| 最终 Piecewise E2 相对 | ΔBrier | ΔNLL | 改善 Seed B/N |
|---|---:|---:|---:|
| E0 | -0.014022 | -0.083965 | 5/5 · 5/5 |
| E1 | -0.000555 | 0.002231 | 2/5 · 2/5 |
| Piecewise_Bias | -0.000302 | -0.001815 | 2/5 · 2/5 |
| Logit_E2 | -0.006954 | -0.052251 | 5/5 · 5/5 |

| Canonical话语 | 可评价话语 | 技术有效Canonical | 未知标签 | 上调比例 | 下调比例 | 原值比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 1623 | 1617 | 1618 | 1 | 0.175478 | 0.821442 | 0.003081 |
### MELD：完整 Test

| 方法 | n | Brier | NLL | ECE15 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 2610 | 0.221280 ± 0.012622 | 0.633532 ± 0.026703 | 0.142618 ± 0.024855 | 0.705968 ± 0.025224 | 0.790707 ± 0.020299 |
| E1 | 2610 | 0.201442 ± 0.006312 | 0.589969 ± 0.014665 | 0.052328 ± 0.005938 | 0.705968 ± 0.025224 | 0.790707 ± 0.020299 |
| Piecewise_Bias | 2610 | 0.206437 ± 0.006737 | 0.601219 ± 0.015136 | 0.064425 ± 0.009068 | 0.694272 ± 0.028300 | 0.784517 ± 0.021269 |
| Logit_E2 | 2610 | 0.203598 ± 0.006617 | 0.595227 ± 0.015271 | 0.041604 ± 0.003505 | 0.691874 ± 0.027468 | 0.781911 ± 0.021343 |
| Piecewise_E2 | 2610 | 0.206523 ± 0.006687 | 0.601629 ± 0.015077 | 0.054751 ± 0.005601 | 0.688870 ± 0.028213 | 0.780460 ± 0.021457 |

| 最终 Piecewise E2 相对 | ΔBrier | ΔNLL | 改善 Seed B/N |
|---|---:|---:|---:|
| E0 | -0.014757 | -0.031904 | 5/5 · 5/5 |
| E1 | 0.005080 | 0.011660 | 0/5 · 0/5 |
| Piecewise_Bias | 0.000086 | 0.000410 | 3/5 · 3/5 |
| Logit_E2 | 0.002925 | 0.006402 | 0/5 · 0/5 |

| Canonical话语 | 可评价话语 | 技术有效Canonical | 未知标签 | 上调比例 | 下调比例 | 原值比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 2610 | 2610 | 2495 | 0 | 0.952644 | 0.003295 | 0.044061 |
### MELD：有效子集

| 方法 | n | Brier | NLL | ECE15 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 2495 | 0.221866 ± 0.012306 | 0.634773 ± 0.026007 | 0.137944 ± 0.024601 | 0.703674 ± 0.025228 | 0.784963 ± 0.020699 |
| E1 | 2495 | 0.203430 ± 0.006323 | 0.594365 ± 0.014645 | 0.051418 ± 0.005208 | 0.703674 ± 0.025228 | 0.784963 ± 0.020699 |
| Piecewise_Bias | 2495 | 0.206339 ± 0.006202 | 0.600971 ± 0.014032 | 0.069251 ± 0.008631 | 0.703674 ± 0.025228 | 0.784963 ± 0.020699 |
| Logit_E2 | 2495 | 0.203370 ± 0.006097 | 0.594702 ± 0.014224 | 0.046723 ± 0.005226 | 0.700123 ± 0.025000 | 0.782382 ± 0.020873 |
| Piecewise_E2 | 2495 | 0.206429 ± 0.006161 | 0.601399 ± 0.013984 | 0.060227 ± 0.004713 | 0.697453 ± 0.024987 | 0.780620 ± 0.020656 |

| 最终 Piecewise E2 相对 | ΔBrier | ΔNLL | 改善 Seed B/N |
|---|---:|---:|---:|
| E0 | -0.015438 | -0.033374 | 5/5 · 5/5 |
| E1 | 0.002999 | 0.007034 | 0/5 · 0/5 |
| Piecewise_Bias | 0.000090 | 0.000428 | 3/5 · 3/5 |
| Logit_E2 | 0.003059 | 0.006697 | 0/5 · 0/5 |

| Canonical话语 | 可评价话语 | 技术有效Canonical | 未知标签 | 上调比例 | 下调比例 | 原值比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 2610 | 2495 | 2495 | 0 | 0.952644 | 0.003295 | 0.044061 |

## 可用性、方向稳定性与证据边界

MODALITY_AVAILABILITY.csv 保留各模态和实际组合的覆盖统计；完整 Test 的无有效干扰话语都保留并回退 C0，不能只报告技术有效子集。上/下调以冻结容差区分，包含全部 Canonical 话语；有效子集方向比例另见CSV。

COEFFICIENT_STABILITY.csv 报告 Fold/Seed 系数均值、离散程度和符号比例。方向稳定不等于增量收益稳定；标准化系数不是因果模态重要性。五个 Seed 共享 Dialogue、各折训练集重叠，不将它们当作独立统计样本宣称显著。

![Exploratory frozen Test reliability](RELIABILITY_DIAGRAM.svg)

Reliability Diagram 采用15个固定分箱，将五 Seed 的 n、置信度和与正确数合并作描述性可视化；这些 seed-observations 不是独立样本，不画独立 Seed 置信区间。

全部结果保持探索性未审核。即使 Test 指标改善，也不证明干扰标签保持、V0 目标脸匹配或正式方法有效；人工审核须绑定具体物理版本，之后重算 K、指标和 mask，并重新验证，不能把当前结果直接改成正式标签。

## 冻结、执行与验证证据

```json
{
  "freeze_then_prediction_seal_then_first_label_read": true,
  "frozen_parameter_bytes_unchanged": true,
  "test_parameter_refits": 0,
  "test_feature_selection": false,
  "formal_protocol_unchanged": true,
  "aggregate_summaries_recomputed_from_per_seed": true,
  "private_validation_and_reused_logit_folds_authenticated": true,
  "publication_fit_calls": 0,
  "publication_raw_test_labels_opened": false,
  "publication_test_probability_arrays_decoded": false,
  "INDEPENDENT_VALIDATION_VERIFICATION": {
    "status": "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM",
    "all_checks_passed": true,
    "counts": {
      "jobs": 10,
      "new_model_vectors": 50,
      "outer_folds": 3150,
      "piecewise_outer_folds": 2520,
      "final_parameter_records": 30,
      "metric_values": 1000,
      "source_hashes": 50,
      "fallback_values": 1275
    },
    "max_absolute_errors": {
      "probabilities": 2.7755575615628914e-16,
      "moments": 0.0,
      "objectives": 5.551115123125783e-17,
      "metrics": 3.3306690738754696e-16,
      "final_objectives": 2.7755575615628914e-17
    },
    "cohort": {
      "IEMOCAP": {
        "canonical_rows": 647,
        "evaluated_rows": 646,
        "active_rows": 640,
        "fallback_rows": 6
      },
      "MELD": {
        "canonical_rows": 1109,
        "evaluated_rows": 1109,
        "active_rows": 1064,
        "fallback_rows": 45
      }
    },
    "checks": {
      "original_validation_C0_r0_bound": true,
      "full_shared_outer_and_inner_dialogue_design": true,
      "train_only_observed_standardization": true,
      "inner_L2_selection_from_recorded_scores": true,
      "piecewise_no_Logit_C0_independent_formula": true,
      "exact_C0_fallback": true,
      "candidate_objective_dominance": true,
      "final_full_validation_parameters_replayed": true,
      "frozen_parameter_SHA_unchanged": true
    },
    "test_assets_opened_by_this_verifier": false,
    "test_labels_or_metrics_opened": false,
    "additional_fits": 0,
    "new_model_forwards": 0
  },
  "INDEPENDENT_TEST_VERIFICATION": {
    "status": "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM",
    "all_checks_passed": true,
    "verified_at_utc": "2026-12-08T06:11:09.713149+00:00",
    "parameters_sha256": "c6a2d3192bbc30b4e4f1daea19d22d394f8db11f4feb09ae4ab82cd4dc5c6384",
    "freeze_lock_sha256": "a08b7357a3ed7b239a8cbc24387a58264698f50ed3137dc706f66be51c150853",
    "prediction_seal_sha256": "729e4851057469a02d75e3ce6b3999e169a1853a6adb72c1ff5dc49fd5da02f0",
    "test_aggregate_sha256": "7038df299e1e239c6414ee3175932c5d77329c7a92a0abd69d4b9ce7d941517e",
    "test_evaluation_lock_sha256": "9d4a5dc9e7bd9bd9cbd61727bd17586862c26a64260fd91e06a69954e72734ab",
    "blind_feature_manifest_sha256": "a69edd1e0b44ab1cf989ecc82680c182f40bce79759dc5acbcd4ee0cb232b719",
    "source_registry_sha256": "cb4cf568759644fda5dc7e8d7cacf743b5106f35c16be5b1be4ef5f3be2654a6",
    "jobs_verified": 10,
    "prediction_values_checked": 105825,
    "max_prediction_replay_errors": {
      "lambda": 4.440892098500626e-16,
      "s": 2.220446049250313e-16,
      "c0": 0.0,
      "e1": 0.0,
      "piecewise_bias": 0.0,
      "logit_e2": 2.220446049250313e-16,
      "piecewise_e2": 2.220446049250313e-16
    },
    "scalar_metrics_independently_checked": 500,
    "paired_delta_metrics_checked": 2500,
    "max_metric_error": 7.355227538141662e-16,
    "direction_proportions_checked": 600,
    "max_direction_error": 0.0,
    "reliability_bin_values_checked": 1500,
    "max_reliability_sum_error": 0.0,
    "summary_values_checked": 1440,
    "max_summary_error": 3.8380756905986857e-16,
    "coverage": {
      "IEMOCAP": {
        "20261203": {
          "canonical": 1623,
          "known": 1622,
          "unknown": 1,
          "active_canonical": 1618,
          "active_known": 1617,
          "fallback_canonical": 5
        },
        "20261204": {
          "canonical": 1623,
          "known": 1622,
          "unknown": 1,
          "active_canonical": 1618,
          "active_known": 1617,
          "fallback_canonical": 5
        },
        "20261205": {
          "canonical": 1623,
          "known": 1622,
          "unknown": 1,
          "active_canonical": 1618,
          "active_known": 1617,
          "fallback_canonical": 5
        },
        "20261206": {
          "canonical": 1623,
          "known": 1622,
          "unknown": 1,
          "active_canonical": 1618,
          "active_known": 1617,
          "fallback_canonical": 5
        },
        "20261207": {
          "canonical": 1623,
          "known": 1622,
          "unknown": 1,
          "active_canonical": 1618,
          "active_known": 1617,
          "fallback_canonical": 5
        }
      },
      "MELD": {
        "20261203": {
          "canonical": 2610,
          "known": 2610,
          "unknown": 0,
          "active_canonical": 2495,
          "active_known": 2495,
          "fallback_canonical": 115
        },
        "20261204": {
          "canonical": 2610,
          "known": 2610,
          "unknown": 0,
          "active_canonical": 2495,
          "active_known": 2495,
          "fallback_canonical": 115
        },
        "20261205": {
          "canonical": 2610,
          "known": 2610,
          "unknown": 0,
          "active_canonical": 2495,
          "active_known": 2495,
          "fallback_canonical": 115
        },
        "20261206": {
          "canonical": 2610,
          "known": 2610,
          "unknown": 0,
          "active_canonical": 2495,
          "active_known": 2495,
          "fallback_canonical": 115
        },
        "20261207": {
          "canonical": 2610,
          "known": 2610,
          "unknown": 0,
          "active_canonical": 2495,
          "active_known": 2495,
          "fallback_canonical": 115
        }
      }
    },
    "original_clean_prediction_sha256": {
      "IEMOCAP/20261203": "67693e6749fa7085eb2b24c3e3df0befe8c84da585603aa9b9ee5066cfd5cac2",
      "IEMOCAP/20261204": "86263821b93f4a77ce40b73f5ffd79f76805ba81b9c89d6c9da6d7a3a4b0edbd",
      "IEMOCAP/20261205": "c5fd620235fb9fdb0073b763c8d6f478544ea950aa96daef8b1aa297513b78cf",
      "IEMOCAP/20261206": "288844df73bcf373e1f885719b64c8597729d897f6b3cefa449f19f43d48ad7f",
      "IEMOCAP/20261207": "2808ed87e073b8f2e747944f6426255771c9f496e839fabdc5c5713bc787cb54",
      "MELD/20261203": "1c561260002ada0157e0f3e9de2c231b6e4092c5928d55d502e804f12aafd5d6",
      "MELD/20261204": "c010c40c7428bcc3f36479a73aeea859912079cdb7d1ffb9ad206bf371f50d68",
      "MELD/20261205": "1dfc600fed14ab60622852657e698e8cb8b231fd11fb80823cbd241db02ef02d",
      "MELD/20261206": "876e6c12b8a87d2d24ecbaecf0428cd6a4fecce99b6cec7f39d2aad4e06d2f89",
      "MELD/20261207": "9731420e70851f2c90be923a7d9c05b075aa17866fe1d4475622656c802d59e3"
    },
    "label_source_sha256": {
      "IEMOCAP": "8ffb024e1c6b60a85edd19e3950020d47f79206013694e430826af03232166f3",
      "MELD": "975e727a8ffe0def2cd6ef4f345b931833f7995168bc8b24261bda7ae52d488a"
    },
    "freeze_precedes_prediction_seal_precedes_first_label_read": true,
    "exact_original_c0_verified": true,
    "exact_unavailable_c0_fallback_verified": true,
    "canonical_identity_order_verified": true,
    "source_masks_identical_across_seeds": true,
    "additional_fits": 0,
    "new_candidates": 0,
    "frozen_outputs_modified": false,
    "uncertainties": [
      "Label-preservation human review remains pending.",
      "This is exploratory Test reuse; it does not establish a final performance claim.",
      "Five seeds share dialogues and are not independent significance-test units.",
      "IEMOCAP retains one unknown-label canonical row; predictions cover it but correctness metrics cannot score it."
    ]
  },
  "VISUAL_QA": {
    "score": 94,
    "verdict": "pass",
    "category_match": true,
    "differences": [],
    "suggestions": [],
    "reasoning": "两库面板、五模型图例、15分箱的正确性与置信度坐标、对角参考线、探索性状态与非独立Seed说明均清晰且无裁切。极端分箱折线反映少量样本，不据此选模型。"
  },
  "unit_tests": {
    "UNIT_TEST_RESULTS.xml": {
      "sha256": "462a2d60ad51f3b261d4d615bbbcdf21dfe96842049ab8bd2453a23ca490e474",
      "tests": 250,
      "failures": 0,
      "errors": 0,
      "skipped": 0
    },
    "UNIT_TEST_RESULTS_ALL_REPOSITORY.xml": {
      "sha256": "48e9ae36d840c579fafaa58983b3f645da6358910c1319552255b5a9e5f6c61c",
      "tests": 401,
      "failures": 0,
      "errors": 0,
      "skipped": 0
    }
  }
}
```

FROZEN_E2_PARAMETERS.json 逐字节复制冻结档案，校验哈希；公开只含校准参数与聚合统计。没有上传原始媒体、逐样本标签/完整 Softmax、模型权重或大型缓存。完整执行与来源哈希见 DATA_SOURCE_MANIFEST.json。

## 科研判断与后续建议

新公式的作用具有数据集依赖性，不能概括为普遍优于 Logit。IEMOCAP 上，D-only、μ-only、D+μ 均优于相同行为列的 Logit，但分段 Bias-only 同样已取得主要收益；因此“分段比 Logit 好”不等于“行为指标有增量”。MELD 上，相同特征 Logit 的 Validation 和 Test Brier、NLL 均优于分段 D+μ。

IEMOCAP 的三个行为模型在 Validation 的平均 Brier、NLL 均劣于同路由分段 Bias-only，D+μ 只有2/5 Seed 双指标改善。MELD 的 D+μ 两个均值略降，但 Brier 4/5、NLL 3/5，仍未达到预设标准；D-only 只有2/5、2/5，μ-only 两个均值变差。因此，两个数据集均没有筛选出稳定增量方法。D+μ 完全按预设负面结果回退规则冻结，Test 不改变这一结论。

互补性也未得到稳定支持：IEMOCAP 的 D+μ 在 Validation 均值上略优于 D-only，却劣于 μ-only；MELD 的 D+μ 劣于 D-only，虽优于 μ-only，但未满足自身增益标准。不能仅凭组合相对某个单指标的改善认定二者互补。

一次性 Test 上，IEMOCAP 分段 D+μ 相对 E0 和相同特征 Logit 均在5/5 Seed 改善 Brier/NLL；但相对分段 Bias-only 只有2/5、2/5，平均改变量仅−0.000301/−0.001810。相对 E1，Brier 均值略低，而 NLL 更高，两个指标分别只有2/5 Seed 改善。MELD 分段 D+μ 对 E0 在5/5 Seed 改善，却在5/5 Seed 均劣于 E1 与 Logit；相对分段 Bias-only 的 Brier/NLL 均值也变差（+0.000086/+0.000410）。这些结果不足以支持采用行为分段 E2 替换现有校准。

下一步优先完成针对实际物理干扰版本的标签保持性审核和 V0 人脸匹配审核，再在新的开发数据或预先固定的验证协议下复验。IEMOCAP 可保留分段 Bias-only 作为简化研究对照，MELD 应优先保留现有 E1/Logit 路线；这不是利用本轮 Test 重选部署方案。本轮 Test 已使用，不能在调整指标、公式、权重、强度或审核筛选规则后，把它再次当作未见过的确认集。

## 实际覆盖与执行范围

Validation 完整可评价分母为 IEMOCAP 646（Canonical647，1条未知标签）和 MELD1109。技术可用并集分别为640条可评价 IEMOCAP（Canonical中同为640）及1064条MELD。只要至少一路真实可用就共享同一校准器，未使用三模态交集作为主评价队列。

Test 全部 Canonical 话语均生成预测：IEMOCAP1623、MELD2610。IEMOCAP1条原始未知标签保持预测且保留在覆盖率分母中，只在需要正确性的评价中排除，最终可评价1622，其中技术有效可评价1617（技术有效Canonical为1618）；MELD2610全部可评价。技术可用并集分别1618/1623（99.69%）、2495/2610（95.59%），其余5和115条逐位精确返回C0。三模态同时可用仅565和336条，未据此丢弃其余话语。

| Test数据集 | Text可用 | Audio可用 | Visual V0可用 | 任一路可用 | 全无效回退 |
|---|---:|---:|---:|---:|---:|
| IEMOCAP | 653/1623 | 1554/1623 | 1458/1623 | 1618/1623 | 5/1623 |
| MELD | 819/2610 | 2462/2610 | 1008/2610 | 2495/2610 | 115/2610 |

Test 复用了所有六个冻结条件的既有干扰与特征缓存；旧签名 q 仅覆盖此前的三模态交集。为满足本轮部分模态方案，补齐缺失的独立 CMERC 前向57,670次（IEMOCAP4,370/Seed、MELD7,164/Seed），连同复用26,605次共84,275个物理条件预测。本轮没有生成新干扰、没有提取新特征，也没有训练CMERC。完整原始Clean批次先复播并验证Top-1完全一致，概率最大误差在签名1e-4容差内；原始上下文、模态mask及批次划分保持不变。每张健康本地GPU同时2个进程，4卡共8槽；设备UUID、原始批次及源码哈希均记录在执行锁。

Test 上调/下调（包含Canonical未知标签但不涉及其GT）分别为IEMOCAP17.55%/82.14%、MELD95.26%/0.33%。这些大方向与各库冻结α和原始校准偏差有关，并非证明某一模态具有因果可靠性。Test ECE15亦不一致：IEMOCAP分段E2为0.077770，高于Bias0.072414与E1 0.071682；MELD分段E2为0.054751，低于Bias0.064425，但高于E1 0.052328与Logit0.041604。不得仅挑一个指标作正面结论。

## 每个Seed的主方案配对变化

以下均为D+μ减去同公式、同路由Bias-only；负数为改善。

| 数据集 | Seed | Validation ΔBrier | Validation ΔNLL | Test ΔBrier | Test ΔNLL |
|---|---:|---:|---:|---:|---:|
| IEMOCAP | 20261203 | -0.000664574 | -0.000297630 | -0.002413789 | -0.009136756 |
| IEMOCAP | 20261204 | -0.003314768 | -0.006988859 | -0.003738728 | -0.010371743 |
| IEMOCAP | 20261205 | +0.001617836 | +0.003456128 | +0.001471761 | +0.003001434 |
| IEMOCAP | 20261206 | +0.004995842 | +0.012957587 | +0.000283996 | +0.000656514 |
| IEMOCAP | 20261207 | +0.003277146 | +0.006785495 | +0.002891166 | +0.006802355 |
| MELD | 20261203 | -0.000502876 | -0.001075131 | -0.000728678 | -0.001431266 |
| MELD | 20261204 | +0.001457630 | +0.003572336 | +0.000139424 | +0.000402505 |
| MELD | 20261205 | -0.000947346 | -0.002194161 | -0.000129160 | -0.000284139 |
| MELD | 20261206 | -0.001182322 | -0.001734351 | +0.001363662 | +0.003848793 |
| MELD | 20261207 | -0.000102988 | +0.000054854 | -0.000215475 | -0.000488197 |

## 数值优化及评价恢复记录

分段Brier关于参数一般并非凸问题。本实现比较identity/分段Bias精确候选与左右导数的多起点L-BFGS结果，并在接近折点或残余梯度较大时作非光滑Powell细化；保存每折优化收据，不宣称已证明全局最优。α不正则化，权重采用历史0.5×L2×平方和约定，β固定1。未因结果较差改变训练协议。

首次封存后评价在读取标签后、写出任何指标汇总前，因原始数值ID与规范字符串ID的哈希比较而中止。修复仅认证原始类型的完整ID列表SHA，再逐项比较规范ID与顺序；标签首次访问时间保留，原十个预测档案和冻结参数的哈希均未变化，没有重拟合或新增候选。恢复记录哈希写入来源清单。这是同一组封存预测的评价恢复，不是再次调参Test。
## 行为系数的方向与稳定性

以下为D+μ主方案全部外层训练折的标准化系数，IEMOCAP60折（12Dialogue×5Seed）、MELD570折（114×5）。由于分段输出关于λ单调，正系数表示该指标相对训练均值增大时倾向上调；α为被减项，α增大倾向下调。不同折重叠且五Seed共享Dialogue，只作描述性汇总。

| 数据集 | 指标 | 系数均值 | 正系数比例 | 负系数比例 |
|---|---|---:|---:|---:|
| IEMOCAP | D_T | -0.008386 | 33.33% | 66.67% |
| IEMOCAP | μ_T | -0.013736 | 26.67% | 73.33% |
| IEMOCAP | D_A | -0.058525 | 0.00% | 100.00% |
| IEMOCAP | μ_A | +0.012561 | 56.67% | 43.33% |
| IEMOCAP | D_V | +0.069811 | 93.33% | 6.67% |
| IEMOCAP | μ_V | +0.012130 | 50.00% | 50.00% |
| MELD | D_T | -0.019858 | 24.04% | 75.96% |
| MELD | μ_T | -0.073544 | 0.00% | 100.00% |
| MELD | D_A | +0.079522 | 100.00% | 0.00% |
| MELD | μ_A | +0.021441 | 59.82% | 40.18% |
| MELD | D_V | +0.103568 | 100.00% | 0.00% |
| MELD | μ_V | -0.028651 | 38.25% | 61.75% |

最稳定的方向是IEMOCAP的D_A全负、MELD的D_A/D_V全正及μ_T全负；同一个Audio D在两库方向相反，μ_A/μ_V在折和Seed间多次变号。因此不存在简单通用的“波动越大越不可靠”规则。D_V方向较稳定也没有使联合方案获得稳定预测增益；共线性、可用性和条件差异都可能影响这些条件系数，不能据此把某模态判定为因果重要。本轮未利用这些事后系数再挑Test特征。

Reliability折线的高、低置信度极端分箱可能仅含少量seed-observations，故曲线会明显波动；分箱计数与充分统计另行公开，不据这些局部波动挑选模型。

所有方法沿用原始Clean Top-1类别，所报告收益仅衡量原始Clean预测正确性的置信度可靠性。Text使用既有Adjective Mild签名版本，Audio使用pitch_p1、pitch_m1和timbre_mild，Visual V0使用occlusion_20和blur_sigma2；未扩大任何模态的干扰覆盖率。
