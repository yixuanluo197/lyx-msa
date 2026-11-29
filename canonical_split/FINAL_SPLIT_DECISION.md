# LYX 标准划分决定

采用 **`lyx-canonical-dialogue-split-v1`** 作为后续正式实验的唯一 Dialogue 划分。两套有序清单已从真实来源生成并冻结。 [固定清单](canonical_split_manifest.json) · [核验记录](split_verification.json)

| 数据集 | Train | Validation | Test | 划分来源 |
| --- | ---: | ---: | ---: | --- |
| IEMOCAP | 108 / 5,163 | 12 / 647 | 31 / 1,623 | CMERC 上游 `iemocap_features_roberta.pkl` 的三个有序列表 |
| MELD | 1,038 / 9,989 | 114 / 1,109 | 280 / 2,610 | MELD 官方 Train / Dev / Test CSV，逐项匹配 CMERC 发布的 RoBERTa 特征列表 |

表中数字依次为 Dialogue 数与 Utterance 数。IEMOCAP 覆盖 151 个 Dialogue，MELD 覆盖 1,432 个 Dialogue。两套划分各自两两互斥，每组无重复。

**IEMOCAP 与论文的关系。** 原论文从 120 个训练池 Dialogue 留出 10% 作为验证，未公示作者实际使用的 12 个 ID。作者原始名单记录为 **UNKNOWN**。LYX 的 12 个验证 ID 来自上游发布文件，保留原始顺序。固定清单取代正式实验中按 XP04 Seed 或官方 helper 重新计算验证成员的做法。 [论文 §4.1 与 Table 1](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf) · [发布特征说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23)

**MELD 与论文的关系。** 论文 Table 1 记录 1,039 个训练 Dialogue。固定版本的公开 CSV 和特征文件都有 1,038 个，三个话语总数均符合论文。LYX 采用可逐 ID 复核的公开文件，保留训练 ID 60 的编号空洞。 [MELD 官方数据仓库](https://github.com/declare-lab/MELD) · [前序逐 ID 审计](https://github.com/yixuanluo197/lyx-msa/tree/c2ef0b28c865c598ef36eae578ba664e9d3eaa24/audits/cmerc_original_paper_split_20261128)

后续正式运行在构建数据集前执行校验。训练和超参数选择分别使用 Train 与 Validation，Test 在模型和方案冻结后用于最终评价。所有 Seed 和实验分支消费同一份冻结 ID。本次只建立数据划分协议与校验入口，未运行实验。 [运行协议与调用方式](CANONICAL_SPLIT_PROTOCOL.md)
