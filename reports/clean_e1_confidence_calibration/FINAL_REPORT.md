# Clean Baseline V1　原始置信度 Logistic 校准

[独立指标与来源审计](INDEPENDENT_AUDIT.md)

IEMOCAP D 与 MELD MinMax B 各使用五个原 Validation-selected Seed。20 个独立校准器均拟合成功。E0 使用 Top-1 Softmax 置信度，E1 仅以该置信度拟合预测正确概率。模型、分类预测和 Test 评价样本在两种状态间保持一致。参数由完整 Clean Validation 拟合并封存后，再应用于签名 Test 预测。 [冻结参数](../../confidence_calibration/clean_e1/E1_PARAMETERS.json)

| 数据集 | 原模型组 | Validation 计分话语 | 分组 OOF 折数 / Seed | Test 计分话语 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | D 全重建 | 646 | 12 | 1,622 |
| MELD | MinMax B | 1,109 | 114 | 2,610 |

## Test 校准结果

下表每格为五 Seed 均值 ± 样本标准差。百分数指标的 Δ 使用百分点。Binary Brier 和 Binary NLL 在正确性二分类上计算，保留原量纲。ECE、MCE、RMSCE 共用 15 个等宽置信度区间。AUROC 和 AUPRC 衡量正确性排序。

| 数据集 | 模型 | 指标 | E0 | E1 | E1−E0 |
| --- | --- | --- | ---: | ---: | ---: |
| IEMOCAP | M³Net | ECE | 12.38 ± 5.09 | 5.21 ± 1.48 | -7.16 ± 5.51 |
| IEMOCAP | M³Net | MCE | 22.76 ± 5.88 | 21.36 ± 13.82 | -1.40 ± 9.15 |
| IEMOCAP | M³Net | RMSCE | 13.32 ± 4.85 | 6.94 ± 1.82 | -6.38 ± 5.24 |
| IEMOCAP | M³Net | Binary Brier | 0.2217 ± 0.0126 | 0.2085 ± 0.0021 | -0.0132 ± 0.0123 |
| IEMOCAP | M³Net | Binary NLL | 0.7123 ± 0.0827 | 0.6046 ± 0.0045 | -0.1077 ± 0.0811 |
| IEMOCAP | M³Net | AUROC | 68.28 ± 0.76 | 68.28 ± 0.76 | +0.00 ± 0.00 |
| IEMOCAP | M³Net | AUPRC | 80.74 ± 0.45 | 80.74 ± 0.45 | +0.00 ± 0.00 |
| IEMOCAP | CMERC | ECE | 13.35 ± 2.73 | 7.17 ± 1.61 | -6.18 ± 4.27 |
| IEMOCAP | CMERC | MCE | 26.16 ± 5.30 | 17.97 ± 3.18 | -8.19 ± 3.71 |
| IEMOCAP | CMERC | RMSCE | 14.42 ± 2.49 | 8.20 ± 1.68 | -6.21 ± 3.97 |
| IEMOCAP | CMERC | Binary Brier | 0.2219 ± 0.0112 | 0.2085 ± 0.0044 | -0.0134 ± 0.0089 |
| IEMOCAP | CMERC | Binary NLL | 0.6901 ± 0.0542 | 0.6042 ± 0.0103 | -0.0858 ± 0.0493 |
| IEMOCAP | CMERC | AUROC | 69.38 ± 1.50 | 69.38 ± 1.50 | +0.00 ± 0.00 |
| IEMOCAP | CMERC | AUPRC | 81.91 ± 1.49 | 81.91 ± 1.49 | +0.00 ± 0.00 |
| MELD | M³Net | ECE | 21.41 ± 1.90 | 5.43 ± 0.15 | -15.98 ± 1.93 |
| MELD | M³Net | MCE | 29.39 ± 1.73 | 20.43 ± 1.05 | -8.96 ± 1.85 |
| MELD | M³Net | RMSCE | 22.64 ± 1.73 | 6.58 ± 0.28 | -16.07 ± 1.84 |
| MELD | M³Net | Binary Brier | 0.2472 ± 0.0088 | 0.2001 ± 0.0039 | -0.0471 ± 0.0086 |
| MELD | M³Net | Binary NLL | 0.6879 ± 0.0184 | 0.5865 ± 0.0091 | -0.1013 ± 0.0182 |
| MELD | M³Net | AUROC | 71.45 ± 1.00 | 71.45 ± 1.00 | +0.00 ± 0.00 |
| MELD | M³Net | AUPRC | 80.36 ± 1.42 | 80.36 ± 1.42 | +0.00 ± 0.00 |
| MELD | CMERC | ECE | 14.26 ± 2.49 | 5.23 ± 0.59 | -9.03 ± 2.61 |
| MELD | CMERC | MCE | 21.33 ± 1.59 | 24.67 ± 11.24 | +3.34 ± 11.18 |
| MELD | CMERC | RMSCE | 15.35 ± 2.50 | 6.39 ± 0.75 | -8.96 ± 2.60 |
| MELD | CMERC | Binary Brier | 0.2213 ± 0.0126 | 0.2014 ± 0.0063 | -0.0198 ± 0.0071 |
| MELD | CMERC | Binary NLL | 0.6335 ± 0.0267 | 0.5900 ± 0.0147 | -0.0436 ± 0.0141 |
| MELD | CMERC | AUROC | 70.60 ± 2.52 | 70.60 ± 2.52 | +0.00 ± 0.00 |
| MELD | CMERC | AUPRC | 79.07 ± 2.03 | 79.07 ± 2.03 | +0.00 ± 0.00 |

### 原始置信度与实际正确率

以平均置信度减去观测正确率作为总体有符号差。正值表示总体过置信，负值表示总体欠置信，这个差可以抵消不同区间的偏差。原始置信度的正确性排序用 AUROC 衡量，概率偏差用 15-bin 校准误差衡量。

| 数据集 | 模型 | E0 AUROC | E0 总体差（百分点） | E1 总体差（百分点） | E0 总体方向 | E0 过置信 Seed |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| IEMOCAP | M³Net | 68.28 | +11.91 ± 5.77 | +3.94 ± 2.22 | 总体过置信 | 5/5 |
| IEMOCAP | CMERC | 69.38 | +12.96 ± 3.04 | +4.60 ± 2.86 | 总体过置信 | 5/5 |
| MELD | M³Net | 71.45 | -21.34 ± 1.94 | +0.38 ± 1.01 | 总体欠置信 | 0/5 |
| MELD | CMERC | 70.60 | -14.07 ± 2.63 | +0.73 ± 0.79 | 总体欠置信 | 0/5 |

四组的原始 AUROC 均高于 50%，原始置信度在这个 Test 上提供了正确性排序信号。

### 跨数据集和模型的改善

以下按五 Seed 平均 Δ ECE 和校准后的绝对 ECE 比较模型。两项度量分别回答改善幅度和最终误差。

- IEMOCAP 上，M³Net Δ ECE -7.16、E1 ECE 5.21%，CMERC Δ ECE -6.18、E1 ECE 7.17%。M³Net 的 ECE 降幅更大。M³Net 的最终 ECE 更低。
- MELD 上，M³Net Δ ECE -15.98、E1 ECE 5.43%，CMERC Δ ECE -9.03、E1 ECE 5.23%。M³Net 的 ECE 降幅更大。CMERC 的最终 ECE 更低。

对两种模型等权，IEMOCAP 的平均 Δ ECE 为 -6.67 个百分点，MELD 为 -12.50 个百分点。Δ Binary NLL 分别为 -0.0968 和 -0.0724。

### Seed 稳定性

下表每格是该指标降低的 Seed 数。恰好相同或升高的每个 Seed 可在逐 Seed 表中核对。这些是固定五 Seed 的描述性结果。

| 数据集 | 模型 | ECE | MCE | RMSCE | Binary Brier | Binary NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | M³Net | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 |
| IEMOCAP | CMERC | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| MELD | M³Net | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| MELD | CMERC | 5/5 | 2/5 | 5/5 | 5/5 | 5/5 |

20 组 E0/E1 的 AUROC 与 AUPRC 在数值精度内相同。

## 冻结分类性能

同一批 Top-1 类别用于 E0 与 E1。下表分类分数在两种状态间完全相同。

| 数据集 | 模型 | Accuracy | Weighted-F1 | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | M³Net | 66.57 ± 0.46 | 66.60 ± 0.56 | 65.84 ± 0.61 |
| IEMOCAP | CMERC | 66.05 ± 1.13 | 66.00 ± 1.01 | 64.42 ± 1.46 |
| MELD | M³Net | 65.59 ± 0.77 | 64.82 ± 0.75 | 48.32 ± 0.99 |
| MELD | CMERC | 65.21 ± 0.48 | 64.53 ± 0.31 | 47.54 ± 0.34 |

## Logistic 系数与 Validation OOF

每个 Dataset × Model × Seed 独立拟合。L2 Logistic 的正则强度、优化器和停止条件保持固定。拦截非有限参数，并检查每个 Seed 的收敛状态。

| 数据集 | 模型 | 截距 a 均值 ± SD [范围] | 斜率 b 均值 ± SD [范围] | 求解迭代范围 |
| --- | --- | --- | --- | ---: |
| IEMOCAP | M³Net | -0.977 ± 0.283 [-1.292, -0.610] | 2.405 ± 0.319 [1.996, 2.770] | 11–12 |
| IEMOCAP | CMERC | -1.291 ± 0.311 [-1.665, -0.942] | 2.825 ± 0.453 [2.468, 3.572] | 6–12 |
| MELD | M³Net | -1.453 ± 0.169 [-1.672, -1.253] | 4.872 ± 0.373 [4.342, 5.260] | 12–13 |
| MELD | CMERC | -1.375 ± 0.181 [-1.584, -1.107] | 4.067 ± 0.261 [3.625, 4.307] | 12–12 |

20 个 b 都为正，因此拟合的数学映射严格单调递增。

Validation 按 Dialogue ID 留一对话生成 OOF 置信度。OOF 只用于泛化诊断。凡拟合失败的折都从 E0/E1 配对的 OOF 分母中同时排除。

| 数据集 | 模型 | 成功折 / 总折（五 Seed） | 覆盖话语 / Seed | OOF ECE E0 | OOF ECE E1 |
| --- | --- | ---: | ---: | ---: | ---: |
| IEMOCAP | M³Net | 60/60 | 646 | 10.62 ± 3.13 | 3.75 ± 0.74 |
| IEMOCAP | CMERC | 60/60 | 646 | 9.17 ± 3.75 | 3.10 ± 1.02 |
| MELD | M³Net | 570/570 | 1109 | 21.74 ± 1.07 | 4.51 ± 0.83 |
| MELD | CMERC | 570/570 | 1109 | 15.18 ± 1.88 | 4.22 ± 1.40 |

## 可靠性图与后续使用

图中先按固定 15 bins 分组，再按每个 bin 的样本数合成五个 Seed 的置信度和正确率。图用于描述固定 Test 上的总体形状。上表数值仍先按 Seed 计算，再做等权汇总。

[Test 可靠性图](RELIABILITY_DIAGRAM.svg) · [IEMOCAP 逐 Seed](IEMOCAP_TEST_E0_E1.md) · [MELD 逐 Seed](MELD_TEST_E0_E1.md) · [逐 Seed CSV](PER_SEED_TEST_METRICS.csv) · [汇总 CSV](SUMMARY_METRICS.csv) · [Validation OOF CSV](VALIDATION_OOF_DIAGNOSTICS.csv)

后续人为干扰输入应使用同一 Dataset、Model、Seed 和 Checkpoint SHA 对应的冻结 E1 参数进行对照。MELD 视觉干扰仍须先通过原有配对推理验收。 [配对推理验收](../paired_inference_acceptance/FINAL_ACCEPTANCE.md)
