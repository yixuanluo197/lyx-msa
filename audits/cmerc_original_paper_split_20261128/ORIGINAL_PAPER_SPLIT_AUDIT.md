# CMERC 原论文 Dialogue 划分一致性审计

审计日期 2026-11-28。范围为 IEMOCAP、MELD、XP04 主实验、Plan B 原始输入 Pilot、MELD 首轮 Reliability Score 和 Protocol B 五折五 Seed。审计只使用代码、运行元数据和身份字段。特征 pickle 含多个槽位，统计只索引 ID、话语列表长度和分组字段。历史 Evaluation 的 NPZ 只取 ID 和 checkpoint 摘要。全程未查阅 Test 标签值、进行模型选择、训练、评分或修改历史实验。

## 审计结论

| 对象 | 论文或数据记录 | 审计结果 |
| --- | --- | --- |
| IEMOCAP 原论文 | Table 1 为 120 个训练池 Dialogue、31 个 Test。§4.1 从训练池留出 10% | 原始特征文件逐 ID 核对通过。作者实际使用的验证 ID 为 **UNKNOWN** |
| IEMOCAP 官方 GitHub | helper 默认 `valid=0.1`，公开训练入口明确传 `valid=0.0` | helper 给出前 12 个 ID。公开入口验证集为空。直接改成 0.1 也有训练与验证重叠，因为 IEMOCAP 训练 loader 未绑定训练 sampler |
| IEMOCAP XP04 | 固定 `split_seed=1475` 洗牌取 12 个 | 与 helper 的 12 个只重叠 3 个，与发布 RoBERTa 特征中的 12 个只重叠 1 个 |
| MELD 原论文与发布数据 | Table 1 写 1039 / 114 / 280，发布 CSV 与 RoBERTa 特征为 1038 / 114 / 280 | 三组 Utterance 数均与论文一致。训练编号 60 在公开数据和特征中均无记录 |
| MELD 公开入口与 XP04 | 公开入口把 raw `trainVid` 用作训练池，XP04 读取三个显式 ID 列表 | 公开训练池合入 114 个 dev Dialogue，实际验证集为空。XP04 三组 ID 与公开 CSV 及 RoBERTa 完全同序 |

论文 DOI 为 `10.1145/3664647.3681515`。本地 PDF 第 4 页 §4.1–4.2 说明留出验证，第 5 页 Table 1 给出统计，第 7 页 §4.6.1 与超参数图报告过 IEMOCAP 验证集结果。采用本地 ACM 排版版面与可访问的同版 PDF 对读。官方仓库固定到 `815c7c060914f5b55db816c0ba3662b11d08552f`，公开主分支有两次提交，第二次只修改 README。检查论文、该提交的完整文件树和公开代码路径后，仍未发现能把某份 IEMOCAP 验证清单绑定到论文运行的记录。 [ACM 论文公开 PDF](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf) · [官方仓库固定版本](https://github.com/HITSZ-HLT/CMERC/tree/815c7c060914f5b55db816c0ba3662b11d08552f)

## IEMOCAP

`IEMOCAP_features.pkl` 按零基槽位 7、8 保存 `trainVid` 和 `testVid`，二者均是有序 `list`。保留原始顺序，不按 Session 或字典键排序。训练池是 Session 1–4，Test 是 Session 5。151 个文件 ID 与 USC 原始数据的转录文件名一一对应。两集合互斥、无重复，合起来覆盖 `videoIDs` 所有键。Utterance 数使用槽位 0 的话语 ID 列表长度。 [IEMOCAP 原始数据说明](https://sail.usc.edu/iemocap/) · [官方 IEMOCAPDataset](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L36)

| 来源或运行 | Train / 训练池 D/U | Validation D/U | Test D/U |
| --- | ---: | ---: | ---: |
| 论文 Table 1 与原始 `trainVid` / `testVid` | 120 / 5810 | §4.1 描述另留 10%，实际 ID 未披露 | 31 / 1623 |
| 官方 helper，完整数据集，`valid=0.1` | 108 / 5146 | 12 / 664 | 31 / 1623 |
| 官方 `train_cm.py` 入口，完整训练池 | 120 / 5810 | 0 / 0 | 31 / 1623 |
| RoBERTa 特征包自带的清单 | 108 / 5163 | 12 / 647 | 31 / 1623 |
| XP04 主实验，`split_seed=1475` | 108 / 5283 | 12 / 527 | 31 / 1623 |

**helper 的成员规则。** `get_train_valid_sampler()` 构造 `range(len(trainset))`，用 `int(valid * size)` 切前缀。验证 sampler 对应 `trainVid[:12]`。两个 `SubsetRandomSampler` 随机化组内遍历顺序，成员由切片决定。另需区分 IEMOCAP 的 loader 实现，`get_IEMOCAP_loaders()` 把 `valid_sampler` 传给验证 loader，训练 loader 却直接遍历整个 `trainset`。传 0.1 时，helper 的训练 sampler 有 108 个 ID，挂到 loader 的实际训练集合仍有 120 个 ID，包含全部 12 个验证 ID。上述 helper 表行记录 sampler 定义的分组。 [官方 sampler 与 IEMOCAP loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L49-L108)

**公开训练入口。** `--testing` 路径和训练循环均显式传 `valid=0.0`。验证 loader 没有 batch，验证函数提供空批次返回。公开循环逐 epoch 评估 Test，并依据 `test_loss` / `test_fscore` 更新代码中的最佳统计或预测，报告也打印 Test 最佳 F-score。该分支证据只描述 GitHub 代码。课程学习阶段可从训练池选取当轮子集，发布的 difficulty 文件键覆盖完整训练池。验证份额始终为零。 [官方入口与评估循环](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L717-L786) · [官方空验证路径](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L361-L380)

**特征包中的实存候选。** `iemocap_features_roberta.pkl` 的槽位 7、8、9 保存 108 Train、31 Test、12 Validation。Train 与 Validation 合并后等于原始训练池，Test 集合相等但顺序不同。官方 IEMOCAP loader 用占位符忽略这三个槽位。该文件足以指明发布包自带的分组，作者是否用它做论文验证仍为 **UNKNOWN**。 [发布数据获取说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [官方槽位读取](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L9-L19)

**XP04 的实际成员。** 冻结代码对原始 `trainVid` 的副本用 `numpy.random.RandomState(1475).shuffle()`，取前 12 个作为验证成员，再按原列表顺序输出 Train 和 Validation。按源码复算后与原始批次的 10 份 IEMOCAP run manifest 逐 ID 同序相符。helper 和 XP04 的验证交集为 `Ses02F_script01_3`、`Ses03F_script03_1`、`Ses02M_impro07`，各有 9 个独有 ID。RoBERTa 候选和 helper 的验证交集仅 `Ses04F_impro07`，与 XP04 的交集仅 `Ses01M_script03_1`。完整 ID 见下表格文件和清单。 [XP04 冻结划分代码](../../experiment_records/04_xp_mainline_validation/code/dataloader.py#L9-L34) · [XP04 运行前 ID 清单](../../experiment_records/04_xp_mainline_validation/preflight/data_and_capacity/input_audit.json) · [IEMOCAP 逐 ID 对照](IEMOCAP_DIALOGUE_SPLIT_COMPARISON.csv)

## MELD

原始 CSV 的数字 `Dialogue_ID` 在 train、dev、test 命名空间内各自编号。按 `train+0`、`dev+1039`、`test+1153` 转成 CMERC 全局 ID 后，三个原始 CSV 的 **13,708 对 Dialogue–Utterance ID** 都与 `MELD_features_raw1.pkl` 槽位 0 逐条对应。官方 CSV 固定到 `e8cedf27b5d2877e198332c957127e16eb214afe`，`feature_sources/mmalign_20261017` 副本与 GitHub 文件逐字节相同。OpenDataLab 本地副本的文件字节不同，提取的两列 ID 序列全部相同。 [MELD 官方数据说明](https://github.com/declare-lab/MELD) · [固定 Train CSV](https://raw.githubusercontent.com/declare-lab/MELD/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/train_sent_emo.csv) · [固定 dev CSV](https://raw.githubusercontent.com/declare-lab/MELD/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/dev_sent_emo.csv) · [固定 Test CSV](https://raw.githubusercontent.com/declare-lab/MELD/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/test_sent_emo.csv)

| 证据 | Train / 训练池 D/U | Validation D/U | Test D/U |
| --- | ---: | ---: | ---: |
| CMERC Table 1 | 1039 / 9989 | 114 / 1109 | 280 / 2610 |
| 发布 CSV 唯一 ID | **1038** / 9989 | 114 / 1109 | 280 / 2610 |
| 发布 RoBERTa `trainIds` / `validIds` / `testIds` | **1038** / 9989 | 114 / 1109 | 280 / 2610 |
| XP04 `resolve_meld_split()` 的实跑 ID | **1038** / 9989 | 114 / 1109 | 280 / 2610 |
| 官方公开训练入口，完整训练池 | **1152** / 11098 | **0** / 0 | 280 / 2610 |

- Train CSV 的原始 ID 为 `0..1038` 去掉 `60`。dev、test 原始 ID 分别为 `0..113` 和 `0..279`。全局 dev 为 `1039..1152`，test 为 `1153..1432`。ID 60 是编号空洞，在官方 Train CSV、raw 特征 `videoIDs`、RoBERTa 清单均无对应记录。成因未获发布者证实。共有 1432 个可用 Dialogue。MELD 数据集论文也报告 1039 个 Train，与当前公开 CSV 存在相同的计数差异。 [MELD 数据集论文](https://aclanthology.org/P19-1050.pdf) · [MELD 逐 ID 对照](MELD_DIALOGUE_SPLIT_COMPARISON.csv)
- 三组全局 ID 两两交集为空，各组 ID 清单无重复。它们的并集等于原始 CSV 与特征的全部 Dialogue 键，遗漏为零。原始 CSV 的 `(split, Dialogue_ID, Utterance_ID)` 无重复。同一 Dialogue 在 CSV 中有多条话语记录属于正常结构。
- 官方 `MELDDataset` 从 raw 特征槽位 7、8 保留 `trainVid` / `testVid`。它读取 RoBERTa 槽位 8、9、10，却通过 raw `trainVid` / `testVid` 构造 `keys`。raw `trainVid` 的 1152 个 ID 精确等于 1038 个 Train 与 114 个 dev 的并集。官方 `get_MELD_loaders()` 让 Train 和 Validation 共用这个 raw 训练池。公开入口显式传 0.0，dev ID 都属于训练池，实际 Validation 为空。若单独用 helper 默认 0.1，在完整池上会切 115 个前缀 ID，取决于 raw `set` 的迭代顺序。本环境重建的这 115 个 ID 与官方 dev 无交集，CSV 与 JSON 保留本次观测的顺序。 [官方 MELDDataset](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L59-L86) · [官方 MELD loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L49-L81) · [官方训练入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L737-L754)
- XP04 验证模式显式传 `split='train'/'validation'/'test'`。按归档版本重放 `resolve_meld_split()`，Train 删除与 `validIds` 的交集，本数据原本就无交集，因此三个角色与 RoBERTa 文件及官方 CSV 的全局 ID **集合和顺序全部相等**。10 份 MELD run manifest 验证同一结论。发布文件支持按可取得的 IDs 复现，Table 1 的 1039 个训练 Dialogue 由现有公开数据无法实现。 [XP04 冻结划分代码](../../experiment_records/04_xp_mainline_validation/code/dataloader.py#L25-L34) · [XP04 MELD loader](../../experiment_records/04_xp_mainline_validation/code/train_cm.py#L392-L420)

## 历史实验的实际成员

下表 D/U 为 Dialogue 数与 Utterance 数。历史 CSV 的每一行提供角色的完整有序 ID，并给出参照集合的交集、双方独有 ID 和可复核的证据。IEMOCAP 作者实际验证 ID 在所有历史比较中均保持 UNKNOWN。当前证据下，没有实验可标成「完全符合原论文」的逐 ID 复现。

| 实验 | IEMOCAP | MELD | 判定 |
| --- | --- | --- | --- |
| XP04 主实验 `20261016T050823Z` | 108/5283 Train、12/527 Validation、31/1623 Test。5 个训练 Seed × baseline、CMERC，各 run 的 ID 同序。与 helper 验证仅重叠 3 个 | 1038/9989、114/1109、280/2610。10 个 run 的三组 ID 与发布 CSV 和 RoBERTa 同序 | IEMOCAP 相对公开实现为「划分规则不同」，原作者实际 Validation 无法确认。MELD 的公开数据 ID 一致，论文口径「无法确认」，且 Train 计数差 1 |
| Plan B 原始输入 Pilot `20261120T143131Z` | XP04 外层 108/5283 Train pool 与 12/527 Validation。梯度 97/4747，内部选模 11/536 | XP04 外层 1038/9989 Train pool 与 114/1109 Validation。梯度 934/8989，内部选模 104/1000 | 「划分规则不同」。外层 Train / Validation 与 XP04 逐 ID 同序。实际梯度和选模角色另作 Train 内切分。无 Test |
| MELD 首轮 Reliability Score `20261122T041838Z_meld_real_scoring` | 本批为 MELD 专项 | 656/6313 base-fit、72/700 base-inner-dev、155/1569 score-fit、155/1407 score-eval。四组合并恰好覆盖原始 MELD Train 的 1038 个 ID | 「划分规则不同」。仅使用原始 Train，和公开 dev / test 的交集均为零 |
| Protocol B 五折五 Seed `20261109T174024Z` 与 `20261110T051531Z` | Session 轮转，只有 fold5 Evaluation 等于完整 Ses05 Test | 按 Season/Episode 分组，五折的 Evaluation 均与公开 Test 有不同成员 | 「使用自定义交叉验证」。每折四角色互斥并覆盖全量数据。不能作为固定 holdout 对照 |

XP04 以冻结的 dataloader 和 `train_cm.py` 重放，核对 20 份运行清单的数据哈希、代码哈希、有序 Dialogue 列表与 split SHA-256，同时核对既有最终评估记录的 split hash。主实验始终使用 Validation 选择 checkpoint。 [XP04 主批次登记](../../experiment_records/04_xp_mainline_validation/BASELINE_REGISTRY.md) · [XP04 验收记录](../../experiment_records/04_xp_mainline_validation/results/acceptance.json)

Plan B 的实际 `dataset.pt` 身份字段与提取清单同序，输入哈希与冻结记录一致。先按 ID 字符串排序，再以各数据集的 Seed 洗牌，取外层 Train 的前 `ceil(0.1*n)` 个作为 inner-dev。两数据集旧 Pilot 的完整原始预测都覆盖各自外层 Validation。每个 120 条 Utterance 的 Pilot 采样都覆盖该数据集的全部外层 Validation Dialogue。随后 2026-11-20 的 MELD 文本匹配探索仅复用相同外层验证池中的 406 条 Utterance、80 个 Dialogue。 [Plan B 训练及选模](../../experiments/xp_caldist_behavioral_calibration/plan_b_raw_input_pilot/20261120T143131Z/BASELINE_REPORT.md) · [Plan B 数据冻结记录](../../experiments/xp_caldist_behavioral_calibration/plan_b_raw_input_pilot/20261120T143131Z/provenance/data_preparation.json)

首轮评分以 Seed 67137 对 Train Dialogue 做 SHA-256 排序，再划为四组。已核对角色清单 SHA、实际输入的身份字段和既有评分输入 ID。既有 K=2 主比较覆盖的 ID 分别为 score-fit 的 72 个、score-eval 的 69 个，详列于历史 CSV。 [首轮评分冻结清单](../../experiments/xp_caldist_behavioral_calibration/plan_b_raw_input_pilot/20261122T041838Z_meld_real_scoring/SPLIT_LOCK.json) · [首轮评分既有核验记录](../../experiments/xp_caldist_behavioral_calibration/plan_b_raw_input_pilot/20261122T041838Z_meld_real_scoring/verification.json)

Protocol B 对 50 个 Seed–fold 运行逐个复核。2026-11-09 阶段的实际训练 batch ID 并集、逐轮 Development ID 和 Calibration 工件 ID 与冻结清单一致。该阶段没有执行 Evaluation。2026-11-10 独立阶段的 50 份历史 Evaluation 工件，其 ID 与同一冻结清单相符，内部 checkpoint 摘要与训练索引相符。49 份终止日志可直接复核。IEMOCAP fold1 seed1475 的终止日志缺失，调度状态记录复用已完成的前向，预测工件仍可校验 ID 和 checkpoint。11 月 10 日独立阶段的本地证据路径和校验值见 SHA-256 清单。2026-11-22 的改写评分在 preflight 停止，属于后续阶段。 [Protocol B 冻结清单](../../experiments/xp_caldist_behavioral_calibration/formal_fivefold_fiveseed/20261109T174024Z/configs/approved_split_manifests.json) · [11 月 9 日验证](../../experiments/xp_caldist_behavioral_calibration/formal_fivefold_fiveseed/20261109T174024Z/verification.json) · [11 月 22 日 preflight](../../experiments/xp_caldist_behavioral_calibration/formal_fivefold_fiveseed/20261122T172717Z_formal_paraphrase_reliability/FINAL_DECISION.md)

| Dataset | Fold | Training D/U | Development D/U | Calibration D/U | Evaluation D/U | 前四角色与固定 Test 的交集计数 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| IEMOCAP | 1 | 84/4216 | 9/488 | 30/1356 | 28/1373 | 28 / 3 / 0 / 0 |
| IEMOCAP | 2 | 80/4001 | 9/507 | 32/1569 | 30/1356 | 28 / 3 / 0 / 0 |
| IEMOCAP | 3 | 80/3847 | 9/505 | 30/1512 | 32/1569 | 28 / 3 / 0 / 0 |
| IEMOCAP | 4 | 81/3819 | 9/479 | 31/1623 | 30/1512 | 0 / 0 / 31 / 0 |
| IEMOCAP | 5 | 83/3911 | 9/526 | 28/1373 | 31/1623 | 0 / 0 / 0 / 31 |
| MELD | 1 | 852/8176 | 141/1363 | 153/1406 | 286/2763 | 175 / 24 / 24 / 57 |
| MELD | 2 | 842/8274 | 143/1284 | 153/1381 | 294/2769 | 178 / 23 / 31 / 48 |
| MELD | 3 | 855/8245 | 138/1435 | 143/1363 | 296/2665 | 161 / 33 / 32 / 54 |
| MELD | 4 | 876/8197 | 141/1398 | 134/1315 | 281/2798 | 159 / 25 / 31 / 65 |
| MELD | 5 | 871/8232 | 143/1454 | 143/1309 | 275/2713 | 167 / 26 / 31 / 56 |

## 交付和溯源

- [IEMOCAP 逐 ID 对照](IEMOCAP_DIALOGUE_SPLIT_COMPARISON.csv) 共 151 行。每个方案的角色内索引为零基，可恢复完整有序清单。
- [MELD 逐 ID 对照](MELD_DIALOGUE_SPLIT_COMPARISON.csv) 共 1432 行。首列为特征全局 ID，同时提供原始 CSV 文件、原始 ID 及其命名空间。
- [历史实验角色对照](HISTORICAL_EXPERIMENT_SPLIT_AUDIT.csv) 提供完整 ID 数组、精确集合差异和证据路径。角色的数组列使用 JSON。Protocol B 的原始别名列沿用冻结清单的 `MELD_train_XXXX`、`MELD_validation_XXXX`、`MELD_test_XXXX`。IEMOCAP 原作者的 Validation 交集无法核定，对应列为空。
- [标准划分清单](CANONICAL_SPLIT_MANIFEST.json) 给出发布数据、重建 helper、实跑 XP04、候选标准及各自的来源状态。IEMOCAP 论文验证 IDs 为 JSON `null` 和 `UNKNOWN`。
- [SHA-256 清单](SHA256_MANIFEST.json) 固定来源字节、上游版本和其余六份交付件。四个已归档特征文件逐成员与本地保留的 `ERC_features.zip` 哈希相符，并与 XP04 历史记录相符。
- [最终划分建议](FINAL_SPLIT_DECISION.md) 给出重新划分或重训的条件。机器可读清单是审计交付，任何现有 loader 或实验目录均未切换。
