# IEMOCAP：六Seed修复协议确认

VALIDATION_SIX_SEED_CONFIRMATION_NOT_TEST_EVALUATION

六Seed固定为1475、20261203、20261204、20261205、20261206、20261207；复用前三个Seed，新增后三个Seed，各运行M³Net及CMERC。全部使用D全重建特征、原Weighted NLL及Phase2.1训练配置和最早Validation W-F1最佳checkpoint。

有效协议：Adam；LR=1e−4，无Scheduler；WD=3e−5；Batch16；FP32；80轮；Dropout=0.5；BN和未打包BiGRU保留；CC/MSCL/CSCL权重=0.005/0.05/0.05。逐Seed有效配置除seed/status外逐项与Phase2完全匹配；特征、Canonical顺序和Train-only配对Teacher来源均核验。

下表前四项为百分数，Brier与NLL不缩放；SD为样本SD(ddof=1)，Brier为mean_i sum_k(p_ik−onehot_yik)^2，不除以6，不能与二元正确性Brier或除以类别数的版本混比。

| 模型 | W-F1 均值±SD % | Macro-F1 均值±SD % | Accuracy 均值±SD % | ECE 均值±SD % | Brier 均值±SD | NLL 均值±SD |
|---|---:|---:|---:|---:|---:|---:|
| m3net | 70.5465±2.3049 | 70.5621±2.6466 | 70.4334±2.3106 | 8.3088±2.1294 | 0.440203±0.016147 | 0.839957±0.046602 |
| cmerc | 68.9645±2.7933 | 67.7324±2.6070 | 68.9370±2.8955 | 10.1042±3.4634 | 0.458653±0.043749 | 0.865828±0.089831 |

各项中位数、范围见IEMOCAP_SEED_SUMMARY.csv；逐Seed配对差值见IEMOCAP_PAIRED_DIFFERENCES.csv。

## 逐Seed稳定性

- weighted_f1：CMERC优于M³Net 2/6，持平0/6，M³Net优于CMERC 4/6。
- macro_f1：CMERC优于M³Net 0/6，持平0/6，M³Net优于CMERC 6/6。
- accuracy：CMERC优于M³Net 2/6，持平0/6，M³Net优于CMERC 4/6。
- ece：CMERC优于M³Net 3/6，持平0/6，M³Net优于CMERC 3/6。
- brier_multiclass：CMERC优于M³Net 1/6，持平0/6，M³Net优于CMERC 5/6。
- nll：CMERC优于M³Net 3/6，持平0/6，M³Net优于CMERC 3/6。

各Seed上的差异保留正负方向；均值排名与逐Seed一致性共同评估，不将单个最好Seed当作稳定优势。

## 留一Seed敏感性（不删样本）

- weighted_f1：主分析均值差=-1.581956pp；任意留一后的范围[-2.013253, -1.077561]pp；平均排名对任意留一保持一致。
- macro_f1：主分析均值差=-2.829681pp；任意留一后的范围[-3.327768, -2.132190]pp；平均排名对任意留一保持一致。
- accuracy：主分析均值差=-1.496388pp；任意留一后的范围[-1.981424, -0.959752]pp；平均排名对任意留一保持一致。
- ece：主分析均值差=+1.795409pp；任意留一后的范围[+0.131793, +2.670822]pp；平均排名对任意留一保持一致。
- brier_multiclass：主分析均值差=+0.018450raw；任意留一后的范围[+0.007189, +0.027250]raw；平均排名对任意留一保持一致。
- nll：主分析均值差=+0.025871raw；任意留一后的范围[-0.003019, +0.051840]raw；平均排名对任意留一存在反转。

20261203不能因较差ECE剔除：其80轮预算、选模、签名、梯度、数据known-mask和预测缓存重放全部通过；详细证据见SEED_20261203_DIAGNOSIS.md。

六Seed共享同一Dialogue划分，均值/SD/中位数及配对差异仅描述训练随机性，不将其当作独立数据样本宣称显著。固定配置和小Seed数不支持普遍优越性结论；本轮没有未修复mask的六Seed匹配对照，不能识别mask修复本身的净收益。

三个旧Seed的原五项指标保留，Brier及置信度来自已有Validation预测与签名Canonical标签的同键复算。历史selection没有单独签名预测缓存，本轮登记first-use SHA并要求原classification/confusion完全重放、连续ECE/NLL绝对差不超过1e−6，不冒称已有更强历史签名。

不读取Test、不使用官方特征、不更改网络结构、不做学习率搜索，不因任一Seed表现不佳重跑或删样本。
