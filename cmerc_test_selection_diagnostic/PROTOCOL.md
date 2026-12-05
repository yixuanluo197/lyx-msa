# CMERC_TEST_SELECTED_DIAGNOSTIC 协议

本诊断用相同模型的不同选轮规则衡量固定 Test 集上的选择偏差。CMERC 每轮先用 Canonical Train 更新参数，然后对固定 Test 集前向。Test 标签参与选轮，因此该集上的最好分数用于诊断，并与历史正式的 Validation 选轮结果并列报告。

| 组 | 来源 | 固定 Seed | 每 Seed CMERC 轮数 | Test 前向 / 计分话语 |
| --- | --- | --- | ---: | ---: |
| IEMOCAP D | `82cc74aa8f7533fbb91e77319f9c1e9064a7e9af` | `20261203`–`20261207` | 80 | 1,623 / 1,622 |
| MELD MinMax B | `d38b868d3ac9d16fc3c52089da3bfe3f187d49e3` 的权重与 `d0c3c401cb407eafdd64db2bfa8e70c9c76c0353` 的 Test 核验 | 同上 | 40 | 2,610 / 2,610 |

## 资产核验

两个数据集使用原归档的 Canonical 划分、三模态特征、训练配置、顺序和有效性掩码。先核验已有 M³Net 的同组同 Seed 最佳权重、选择记录、配置、Test 预测及指标与原 Train Difficulty 的 SHA-256，再核验已有 CMERC 的历史选轮和指标。Difficulty 的来源为对应 Seed 的冻结 M³Net 和 Canonical Train。归档的角色、键与摘要必须一致。 [来源清单](manifests/SOURCE_ASSETS.json)

M³Net 的运行次数为零，全部指标直接引用原 Validation-selected Test 记录。原 CMERC 每轮权重完整时可以依次前向。只有归档的最佳和最后 Checkpoint 时，按相同 Seed 和模型配置从头训练 CMERC。运行目录独立保存本轮权重、日志及配置。

## 训练和选轮

沿用归档的 CMERC 初始化、Adam、课程比例和排序、每轮重置 Seed、Batch 组织、旧损失和各项系数。CMERC 辅助损失所用的同轮冻结快照沿用原训练实现，课程 Difficulty 全程读取原归档。仅 Train 执行反向传播。Test 前向在 `eval()` 和无梯度上下文执行，逐轮指标计算使用同一个有序话语集合与已知标签掩码。

所有 Seed 运行完计划轮数。最佳轮取未四舍五入的 Test Weighted-F1 最大值并在完全相同的分数上保留最早轮。每轮记录分类损失、Accuracy、Weighted-F1、Macro-F1、ECE、MCE、NLL、多分类 Brier。ECE、MCE 用 15 个等宽置信度箱。历史 Test 指标通过原文件的精度读取。

## 对照与解释

每个 Seed 报告原 Validation-selected CMERC 在 Test 上的分数、新 Test-selected CMERC 的分数、两个对应轮次以及同 Seed 差值。另取本次训练在原 Validation 最佳轮的分数，从相同训练轨迹分离选轮差与固定轮次上的重训差。所有均值和样本标准差均基于预先固定的五个 Seed，配对 t 区间描述固定 Test 上的训练 Seed 波动。

发布代码的图模型分支每轮评价 Test，按严格改善更新最好 Test W-F1。发布代码先将该值四舍五入到两位，主入口传 `valid=0.0` 和两个 DataLoader worker。其最低 Test Loss 分支还会更新用于分类报告的标签和预测数组。本次只复现逐轮使用 Test 选取最高分的行为，沿用原 Canonical 划分、训练组织、掩码和未舍入精度。选中模型的全部指标来自同一最高 W-F1 轮。每个 Seed 同时记录按发布代码两位精度可选出的轮次，供判断这一精度差异的实测影响。 [发布代码主循环](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L737-L773) · [发布代码的 W-F1 精度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L368-L381)
