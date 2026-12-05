# 冻结模型 Test 指标表

所有 Clean 数值来自五个原验证集选模权重的归档 Test 预测。表中为五 Seed 均值 ± 样本标准差（ddof=1）。Corrupted 全量 Test 尚未运行，统一标为 N/A。

## 表 1　分类性能

### IEMOCAP

| 模型与条件 | Accuracy | Weighted-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| M³Net Clean | 66.57 ± 0.46 | 66.60 ± 0.56 | 65.84 ± 0.61 |
| CMERC Clean | 66.05 ± 1.13 | 66.00 ± 1.01 | 64.42 ± 1.46 |
| M³Net Corrupted | N/A | N/A | N/A |
| CMERC Corrupted | N/A | N/A | N/A |

### MELD

| 模型与条件 | Accuracy | Weighted-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| M³Net Clean | 65.59 ± 0.77 | 64.82 ± 0.75 | 48.32 ± 0.99 |
| CMERC Clean | 65.21 ± 0.48 | 64.53 ± 0.31 | 47.54 ± 0.34 |
| M³Net Corrupted | N/A | N/A | N/A |
| CMERC Corrupted | N/A | N/A | N/A |

## 表 2　分类别 F1

### IEMOCAP

| 模型与条件 | Happy | Sad | Neutral | Angry | Excited | Frustrated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M³Net Clean | 51.19 ± 3.73 | 78.71 ± 1.91 | 67.18 ± 0.66 | 64.29 ± 2.23 | 75.99 ± 2.17 | 57.67 ± 2.92 |
| M³Net Corrupted | N/A | N/A | N/A | N/A | N/A | N/A |
| CMERC Clean | 43.89 ± 10.09 | 77.30 ± 2.07 | 67.50 ± 0.83 | 63.29 ± 1.48 | 74.50 ± 2.72 | 60.05 ± 2.99 |
| CMERC Corrupted | N/A | N/A | N/A | N/A | N/A | N/A |

### MELD

| 模型与条件 | Neutral | Surprise | Fear | Sadness | Joy | Disgust | Anger |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M³Net Clean | 78.80 ± 0.46 | 57.90 ± 1.47 | 22.30 ± 1.85 | 40.20 ± 1.78 | 61.46 ± 1.76 | 25.34 ± 3.02 | 52.22 ± 1.72 |
| M³Net Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| CMERC Clean | 78.65 ± 0.32 | 56.98 ± 1.09 | 18.92 ± 3.45 | 39.82 ± 1.72 | 62.22 ± 0.52 | 24.96 ± 1.95 | 51.25 ± 0.47 |
| CMERC Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 表 3　置信度校准

### IEMOCAP

| 模型与条件 | Weighted-F1 | CEL | ECE ↓ | MCE ↓ | RMSCE ↓ | AUROC ↑ | AUPRC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M³Net Clean | 66.60 ± 0.56 | 355.56 ± 52.63 | 12.38 ± 5.09 | 22.76 ± 5.88 | 13.32 ± 4.85 | 68.28 ± 0.76 | 80.74 ± 0.45 |
| CMERC Clean | 66.00 ± 1.01 | 261.83 ± 36.18 | 13.35 ± 2.73 | 26.16 ± 5.30 | 14.42 ± 2.49 | 69.38 ± 1.50 | 81.91 ± 1.49 |
| M³Net Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| CMERC Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

### MELD

| 模型与条件 | Weighted-F1 | CEL | ECE ↓ | MCE ↓ | RMSCE ↓ | AUROC ↑ | AUPRC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M³Net Clean | 64.82 ± 0.75 | 220.38 ± 21.04 | 21.41 ± 1.90 | 29.39 ± 1.73 | 22.64 ± 1.73 | 71.45 ± 1.00 | 80.36 ± 1.42 |
| CMERC Clean | 64.53 ± 0.31 | 231.90 ± 27.33 | 14.26 ± 2.49 | 21.33 ± 1.59 | 15.35 ± 2.50 | 70.60 ± 2.52 | 79.07 ± 2.03 |
| M³Net Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| CMERC Corrupted | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

Weighted-F1 是分类参照列。除 CEL 为总量外，表中指标均用百分数。CEL 为论文概率尺度，发布实现使用的对数概率尺度另列于 CSV。ECE、MCE、RMSCE 使用 15 个等宽置信度箱。AUROC、AUPRC 以预测正确性为目标，使用 Top-1 Softmax 置信度。

## 计分样本与视觉覆盖

| 数据集 | Test 总话语 | 已知标签话语 | 原始重建视觉有效 | 冻结视觉掩码有效且标签已知 |
| --- | ---: | ---: | ---: | ---: |
| IEMOCAP | 1623 | 1622 | 1459 | 1457 |
| MELD | 2610 | 2610 | 1034 | 1008 |

V、TV、AV、TAV 应在对应条件中报告 Clean/Corrupted 共用的实际视觉有效样本数。本次尚无此类 Test 配对，各条件的实际数均为 N/A。固定视觉掩码下的 Clean 参考值见 CSV 中的 `common_visual_known`。

[计算口径与审计](METRIC_AND_DATA_AUDIT.md) · [逐 Seed 指标](per_seed_metrics.csv) · [汇总指标](summary_metrics.csv)
