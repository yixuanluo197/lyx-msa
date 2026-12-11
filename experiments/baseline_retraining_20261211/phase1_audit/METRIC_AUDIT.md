# M³Net 与 CMERC 指标审计

## 范围与结论

本轮固定 IEMOCAP D 全重建、MELD MinMax B 音频＋Visual V0，五 Seed 为20261203–20261207。源码从 `/data2/yb/paper/lyx-msa/CMERC` 只读检查。**没有读取任何 Test 标签或预测数组，没有运行 Test 前向，没有重新计算任何真实 Test 分箱或话语级统计。** 历史 Test 数值仅引用已发布的聚合 CSV/报告。`reports/baseline_metrics_tables/generate_tables.py` 仅静态阅读，绝未执行，因为该脚本的正常用途会读取封存 Test 标签与概率。

**已证实：当前主表的 Accuracy、Weighted-F1、Macro-F1、15-bin ECE/MCE/RMSCE、正确性 AUROC/AP 和双尺度 CEL 实现具有明确口径；9组合成数组探针通过，未发现能解释两库 ECE 差异的已证实计算错误。** 这不等于训练代码无错误，也不等于本轮重新认证了所有历史逐话语预测。训练监督、FocalLoss、Padding/BN 等问题须结合另外三份审计；目前无法通过聚合分数因果归责。

`downstream_v2/metrics.py`、`evaluation_metrics.py`、`scripts/evaluate_checkpoint.py` 与本分支父提交 `2d7477e795e1adfeb3d0c7261fcdf007c286b109` 逐字节一致。当前原工作区 HEAD 为 `05c1789d9e1eeebc23869d55a62f90c2765d35fb`；这三个源码文件没有本地修改。历史汇总源版本和模型身份来自已发布的 `SOURCE_HASHES.json`，不是把本轮分支号误认为当年的训练版本。

## 计算定义与实际源码

下表路径均相对于只读源码根目录；行号为本轮审计时的实际文件。

| 指标 | 实际定义与量纲 | 证据位置 |
|---|---|---|
| Accuracy | `100×mean(y==argmax p)`；每条已知标签话语等权 | `scripts/evaluate_checkpoint.py:99–153`，特别是148行 |
| Weighted-F1 | 先由完整固定类别混淆矩阵得到每类F1，再按真实类别支持数加权；零除为0 | 同文件107–150行；没有micro-F1替代 |
| Macro-F1 | 固定IEMOCAP6类/MELD7类的F1等权均值；无支持类别也保留并赋F1=0 | 同文件107–150行 |
| ECE15 | `100×Σ_b(n_b/N)×|accuracy_b−mean_confidence_b|` | `evaluation_metrics.py:31–76` |
| MCE15 | `100×max_b |accuracy_b−mean_confidence_b|`，只对非空箱求最大值 | 同文件43–77行 |
| RMSCE15 | `100×sqrt(Σ_b(n_b/N)×gap_b²)`，是分箱加权误差 | 同文件43–78行 |
| AUROC | 正类为Clean Top-1正确，分数为`max p`；不是多类情绪one-vs-rest AUC | 同文件31–33、67–80行 |
| AUPRC | `average_precision_score(correct,max p)`，即Average Precision；不是梯形积分PR曲线面积 | 同文件67–80行 |
| CEL（论文概率尺度） | 五路移除视图中，真实类别概率相对完整预测的正增量总和：`Σ_view Σ_i max(0,p_removed(y_i)−p_full(y_i))`；总量，不是百分数/均值 | `downstream_v2/metrics.py:45–65`，特别是58–59行；`evaluation_metrics.py:85–108` |
| CEL（发布代码兼容尺度） | 相同运算作用于log概率；另名`cel_reference_logp`，不可与概率尺度直接比较 | `downstream_v2/metrics.py:60–65`；官方CMERC `815c7c0:train_cm.py:261–282`以log_prob作rank差值 |

置信度箱使用 `((b−1)/15,b/15]`，`searchsorted(..., side="left")` 将恰落上边界的置信度归入较低箱；空箱不参与MCE。最大Softmax置信度大于0。`downstream_v2/metrics.py:101–102`要求正整数分箱数，当前正式调用默认15（`audio_visual_reconstruction/downstream.py:284–287`）。

CEL总量随评价话语数及有效移除视图变化，跨IEMOCAP与MELD不能把绝对总量大小直接解读为模型优劣。保持相同队列、视图与尺度时才作配对比较。

类别顺序固定为：

- IEMOCAP：`happy, sad, neutral, angry, excited, frustrated`（`scripts/evaluate_checkpoint.py:35–47`）。
- MELD：`neutral, surprise, fear, sadness, joy, disgust, anger`（同文件48–60行）。

## 分母、掩码与报告汇总

`downstream_v2/metrics.py:85–99`先应用标签掩码，再计算分类和校准；`label_mask`显式传入时优先，监督行中出现−1或越界类别会报错。`_pair`（26–42行）对保留行验证概率有限、[0,1]范围及归一化，输入概率与log概率须一致。合成探针验证未知行即便含NaN也在评分前被排除，没有把未知标签当成错误预测。

实际评价入口 `audio_visual_reconstruction/downstream.py:281–287` 将 `all_known` 定义为原始标签非负，另建 `common_visual_known` 子队列。**主表分母取全部已知标签话语，不要求三模态共同有效**；视觉缺失不自动剔除该话语。历史已发布分母为 IEMOCAP Test 1622/1623（1条未知）、MELD Test 2610/2610；本轮只引用既有报告，不重新核验 Test 个体标签。Train/Validation真实对齐见 `FEATURE_INPUT_AUDIT.md`。

同一入口284行的`official_cache`是备用标签队列的名字，不能据此断言模型输入用了官方特征。当前历史主表生成器使用`COHORTS=(all_known,common_visual_known)`（`generate_tables.py:26`），主展示取`all_known`。特征值是否全部来自LYX重建另由特征审计逐数组验证。

`audio_visual_reconstruction/downstream.py:277–280` 在一个模态缺失的行，将该模态的移除输出对齐为完整输出，故该模态对该行的CEL贡献为0，避免把间接上下文差异错误归给缺失模态。五路为文本、音频、视觉、说话人内上下文、说话人间上下文（`downstream_v2/metrics.py:10`）；少一路会拒绝计算。

历史汇总 `generate_tables.py:201–223` 对每个模型、数据集、队列逐Seed算指标，再求五Seed算术均值和样本标准差 `ddof=1`；检查Seed恰为20261203–20261207。**先合并五Seed预测再算ECE，不等于逐Seed ECE均值**。仅Reliability Diagram为描述总体形状时可合并分箱充分统计，不能拿该曲线的单一ECE替换主表。五Seed共享同一批Dialogue，均值±SD描述训练随机性的变化，不是独立样本显著性证据。

## 历史Clean Test参照：保持原数值

以下直接摘录 `reports/baseline_metrics_tables/TABLES.md:49–65`，没有在本轮重算Test。

| 数据集 | 模型 | ECE15 % | MCE15 % | RMSCE15 % | 正确性AUROC % | 正确性AP % | CEL概率总量 |
|---|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP | M³Net | 12.38±5.09 | 22.76±5.88 | 13.32±4.85 | 68.28±0.76 | 80.74±0.45 | 355.56±52.63 |
| IEMOCAP | CMERC | 13.35±2.73 | 26.16±5.30 | 14.42±2.49 | 69.38±1.50 | 81.91±1.49 | 261.83±36.18 |
| MELD | M³Net | 21.41±1.90 | 29.39±1.73 | 22.64±1.73 | 71.45±1.00 | 80.36±1.42 | 220.38±21.04 |
| MELD | CMERC | 14.26±2.49 | 21.33±1.59 | 15.35±2.50 | 70.60±2.52 | 79.07±2.03 | 231.90±27.33 |

### IEMOCAP：为什么CMERC的ECE反而更高？

已证实的描述性证据：历史 `reports/clean_e1_confidence_calibration/FINAL_REPORT.md:47–56` 报告原始平均置信度减去正确率为 M³Net **+11.91±5.77百分点**、CMERC **+12.96±3.04百分点**，两者都是5/5 Seed总体过置信；CMERC没有在总体置信度偏差上改善。相应ECE均值从12.38变为13.35，方向一致。整体有符号差只给ECE一个下界，会抵消不同箱的正负差；不能用它替代逐箱ECE，也不能从均值差0.97宣称统计显著。

CMERC的正确性AUROC略高、CEL更低与ECE更高可以同时成立：排序衡量谁更可能正确，CEL衡量移除视图下真类概率正增量，ECE衡量预测置信度与经验正确率的匹配，三者不是同一目标。当前证据不支持“CEL低所以ECE一定低”，也不支持凭相近F1判断CMERC的辅助损失完全没生效。

### MELD：为什么CMERC的ECE明显更低？

同一份历史报告的总体差为 M³Net **−21.34±1.94百分点**、CMERC **−14.07±2.63百分点**，都是总体欠置信；CMERC的概率尺度更接近实际正确率，故ECE从21.41降到14.26的描述性方向有依据。同时其AUROC/AP略低，说明较好的概率校准并不要求更好的正确性排序。这个结论只描述当前冻结模型的已有历史统计。

### 尚未证实的因果解释

从数学机制看，CC的一项活跃hinge为 `detached_logp_removed(y)−logp_full(y)` 时，对完整预测logits的梯度为 `p−onehot(y)`，梯度下降倾向提高真类支持度；这由官方 `815c7c0:train_cm.py:261–282` 的单向rank式子可直接推导。它说明目标可能改变概率尺度，却不保证所有样本的Top-1置信度都上升。既有总体有符号差在两库相对M³Net分别向正方向移动1.05和7.27百分点，与“过置信库可能更差、欠置信库可能更好”的解释相容；这不是控制其他因素后的CC效应估计，也不等于平均置信度本身增加同样数值。

CMERC真类置信度rank目标、MELD发布FocalLoss的实现语义、Train未知标签监督、BN与Padding、五Seed选模轮次都可能影响概率尺度。把这些因素认定为上述ECE差异的具体原因，需要固定重建特征与数据划分，在Validation上进行受控消融，并记录各损失梯度与置信度分布。本Phase1没有启动这些实验，也没有使用历史Test来设计或选择学习率。源码/训练问题的确认程度以另外三份审计为准，不能由指标相关性替代因果证据。

## 已证实的口径风险与处理优先级

| 项目 | 当前状态 | 后续处理 |
|---|---|---|
| 指标核心公式 | 合成探针支持实现正确；未发现当前主表公式错误 | 重训练保留固定类别、known-mask、15bins和百分数单位 |
| 概率CEL与logp CEL | 当前wrapper正确分列；底层函数的参数名/docstring固定写logp，实际可接受两尺度 | 保留双字段；未来可澄清命名/文档，不改历史值；任何新损失配置明确尺度 |
| RMSCE与正确性RMSE | 当前分别实现，无混淆 | 禁止把`rmse_correctness`列当成RMSCE |
| 多分类Brier/NLL与正确性二分类Brier/NLL | 下游指标和后续E1/E2目标不同 | 报告必须标明目标与是否除以类别数；禁止直接比较数值大小 |
| AUPRC名称 | 实现是AP而非梯形PR-AUC | 后续仍用AP并在论文/表注明；保持历史可比 |
| per-Seed汇总与pooled图 | 当前主表先算Seed再均值/样本SD | 固定两种用途；报告小样本MCE对极端空/稀疏箱的敏感性 |
| 历史Test复算证据 | 既往独立审计曾核对逐Seed指标（`INDEPENDENT_AUDIT.md:18–27`）；本轮只读该审计摘要 | 本轮不能声称重新独立复算真实Test，也不为后续重新开放Test提供依据 |

## 合成数组验证

执行命令：

```bash
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
  experiments/baseline_retraining_20261211/phase1_audit/metric_probes.py \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --output experiments/baseline_retraining_20261211/phase1_audit/METRIC_EVIDENCE.json
```

结果：**9组探针全部PASS**。两库独立sklearn分类/排序、手算校准误差、精确分箱边界、未知标签排除、固定缺失类别Macro-F1、概率/logp CEL、单一正确性类别不可估计、无效输入拒绝、逐Seed与pooled区别均通过。最大绝对误差：分类3.55×10⁻¹⁵百分点、校准4.41×10⁻¹³百分点、排序3.38×10⁻¹³百分点、CEL2.22×10⁻¹⁶。差异来自返回值12位小数舍入；没有加载模型权重或原始/官方特征。

`metric_probes.py`是附加审计代码，只生成合成数组。它不提供Test数据读取入口。输出 `METRIC_EVIDENCE.json` 只含聚合检查结果、类别顺序和来源哈希，不包含逐话语标签或概率。

## 来源SHA-256

完整实际路径与本轮读取版本如下；行号证据见前文。

| 实际文件 | SHA-256 |
|---|---|
| `/data2/yb/paper/lyx-msa/CMERC/downstream_v2/metrics.py` | `80174ec5be3c865e5e2bd4839b2f69d8833cb9fae66d8ac6fbf17646dbeb0830` |
| `/data2/yb/paper/lyx-msa/CMERC/evaluation_metrics.py` | `ed831a1f38d5706d6d47d7310d03e8b35f6eb4573623c9650934c638d65835c8` |
| `/data2/yb/paper/lyx-msa/CMERC/scripts/evaluate_checkpoint.py` | `3e2aefb6dc65843760cc124c34e96651c93f2dc08abdb86b8748dcfd2b332dd5` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/generate_tables.py` | `5fc883c766ed0b2c0dab37a74fdb6b7dcebd96100a8b82fc1078991ebbc976dd` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/TABLES.md` | `816171ef17a3da4551f157f5a14d9a58bd5614bc4a3597b7e3209767b8f5e496` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/METRIC_AND_DATA_AUDIT.md` | `afef7e4146f44adcae9a03bc391b1d1e9f8975af712b3ff0618c9e84b8c6fa30` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/summary_metrics.csv` | `250af5dcdea38f789c7babccaa87d06663a25d67d44e4df8008a0fc51995145a` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/per_seed_metrics.csv` | `af83832ad920252b190f52ede9fabd3430864e844b8a6db1d7d9e503f9aac33a` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/baseline_metrics_tables/SOURCE_HASHES.json` | `fb1892f893228b486d86f465ecde115ecef55262b513bce6eeb29490969583e1` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/clean_e1_confidence_calibration/FINAL_REPORT.md` | `4fa4f441b78a0e228f3f720a9fda1297c3025ce4543b0060ff202185e4988fca` |
| `/data2/yb/paper/lyx-msa/CMERC/reports/clean_e1_confidence_calibration/INDEPENDENT_AUDIT.md` | `bccae40f039625267032fd49f0d33e23ffc92f6e4c963865f7db252968e05746` |
| `/data2/yb/paper/lyx-msa/CMERC/audio_visual_reconstruction/downstream.py` | `9d7b9f3a4616839a29e677c2eb466fbd4b6f1b69fb08a549ca1fe9de52340e89` |

官方源码对象：`git -C /data2/yb/paper/lyx-msa/CMERC show 815c7c060914f5b55db816c0ba3662b11d08552f:train_cm.py`；SHA-256为`fd3dbe7dc5e6c50ee5e884ce34e6f434aeb765059b9760c9b5cc8fb17a439717`。[固定版本261–282行](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L261-L282)。
