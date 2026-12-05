# 冻结 Test 指标与数据来源审计

## 评价范围

每个数据集使用 M³Net 和 CMERC 各五个已冻结权重，Seed 为 `20261203` 至 `20261207`。本次从归档完整 log-softmax 和文本、音频、视觉、说话人内上下文、说话人间上下文五路移除输出重新计算指标。没有模型重新前向、重新训练或全量 Corrupted Test。Corrupted 单元格为 N/A。Validation 配对工程验收属于独立交付。

| 数据集 | 锁定资产 | Test 对话 | Test 总话语 | 指标分母 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | `82cc74a` 的 D 全重建组 | 31 | 1,623 | 1,622 个已知标签话语 |
| MELD | `d38b868` 的 MinMax B 模型和 `d0c3c40` 的 Test 封存清单 | 280 | 2,610 | 2,610 个已知标签话语 |

从发布版本读取两个模型组的原 Test 封存摘要、二十个最优权重的 SHA-256、配置、选模记录和 Test 预测摘要。历史诊断的资产索引只用于定位归档，用原发布 Commit 中的清单逐一核实索引里的权重及 Test 预测。二十份选模记录均为 Validation Weighted-F1。重算结果逐项核对原 Test 指标文件，含类别 F1、校准指标及两种 CEL。四个五 Seed W-F1 均值和样本标准差均核验通过。私有标签只在已封存的测试集上参与指标计算。所有权重、类别标识和数组位置通过有序 Dialogue ID、Utterance ID 与源索引核验。 [来源与 SHA-256](SOURCE_HASHES.json) · [IEMOCAP 原清单](https://github.com/yixuanluo197/lyx-msa/blob/82cc74aa8f7533fbb91e77319f9c1e9064a7e9af/audio_visual_reconstruction/UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json) · [MELD 原清单](https://github.com/yixuanluo197/lyx-msa/blob/d0c3c401cb407eafdd64db2bfa8e70c9c76c0353/meld_minmax_final/MELD_AUDIO_FINAL_SHA256.json)

## 指标口径

- **分类。** Accuracy 为正确话语比例。各类 F1 根据固定标签字典计算。Weighted-F1 是按真实类别支持数加权的 F1，Macro-F1 对所有固定类别等权。各 Seed 独立计算，然后汇总算术均值和样本标准差（`ddof=1`）。
- **校准误差。** 置信度为 Top-1 Softmax 概率。对 15 个等宽箱 `((m−1)/15,m/15]`，记箱内正确率与平均置信度的差为 `g`，话语占比为 `w`。ECE 为 `Σ w|g|`，MCE 为非空箱最大 `|g|`，RMSCE 为 `sqrt(Σ wg²)`。RMSCE 使用箱间加权，和逐话语正确性 RMSE 是不同指标。
- **正确性排序。** 真实类别等于 Top-1 预测为正类。AUROC 与 AUPRC 使用同一 Top-1 Softmax 置信度。AUPRC 按当前仓库的 `average_precision_score` 计算，即在召回增量上进行 Precision 加权。分类与校准误差以百分数报告，AUROC/AUPRC 也转换为百分数。
- **CEL。** 原论文式（2）至（4）定义单路正向置信度增量，式（10）汇总模态和上下文。表 3 的 CEL 按论文概率尺度，对每个已知标签话语、每路移除求 `max(0, P_removed(y) − P_full(y))` 后求和。CSV 的 `cel_reference_logp` 保留相同五路在 log-softmax 上的正差总和，便于核对发布实现中基于 `log_prob` 的增量逻辑。两种 CEL 都是总量。冻结评价曾在视觉或音频缺失时把该模态的移除视图对齐到完整预测，本次重算复用归档视图。 [CMERC 论文式（2）至（4）、式（10）与表 5](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5) · [CMERC 发布实现的移除增量](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L241-L282) · [仓库指标实现](../../downstream_v2/metrics.py)

## 视觉覆盖与配对分母

MELD Test 重建视觉有效 1,034 条，缺失 1,576 条。正式下游模型沿用原实验的官方有效掩码与重建有效掩码交集，实际可观察 1,008 条，缺失或因原协议交集屏蔽 1,602 条。由原协议交集规则屏蔽的 26 条话语保留原位置，原始载入的缺失视觉特征为零且有缺失原因。IEMOCAP 在全部 1,623 条中有 1,459 条重建视觉有效，交集有效 1,458 条，计分时排除其中一条未知标签后为 1,457 条。

| MELD 视觉条件 | 冻结掩码已知标签上限 | 实际配对 Test 样本 |
| --- | ---: | ---: |
| V | 1,008 | N/A |
| TV | 1,008 | N/A |
| AV | 1,008 | N/A |
| TAV | 1,008 | N/A |

正式视觉干扰按单一类型及强度分别锁定 Clean 和 Corrupted 的同一有效话语键；两侧均须通过模态有效性和输入 QC。已存在的冻结掩码只提供候选集合。逐类别和逐 Dialogue 的原始有效、冻结有效及缺失数见下表文件。CSV 内 `common_visual_known` 行为该固定候选集合的 Clean 参考，主表使用 `all_known`。 [按类别](MELD_TEST_VISUAL_BY_CLASS.csv) · [按 Dialogue](MELD_TEST_VISUAL_BY_DIALOGUE.csv)

## 文件与复算

- [Markdown 三组表](TABLES.md) 与 [LaTeX 六张子表](TABLES.tex)
- [全部五 Seed 指标](per_seed_metrics.csv) 与 [均值及样本标准差](summary_metrics.csv)
- [生成脚本](generate_tables.py) 与 [SHA-256 证据](SOURCE_HASHES.json)

在具备原冻结归档和项目评估依赖的环境，从仓库根目录运行以下命令。归档根目录可以用 `--asset-root` 指定。导出包含聚合数值和摘要。

```bash
python -B reports/baseline_metrics_tables/generate_tables.py --output <output-directory>
```
