# 最终划分决定

## 对照结论

1. **IEMOCAP 原论文没有公开具体 Validation Dialogue ID。** Table 1 给出 120 个训练池 Dialogue 和 31 个 Test，§4.1 规定从训练池留出 10%。RoBERTa 特征包确实提供一份 12 个 ID 的 Validation 清单。它与论文运行的对应关系为 **UNKNOWN**。 [论文 §4.1 与 Table 1](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf) · [官方特征读取](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L19)
2. **CMERC 公开训练入口的 Validation 为空。** 两个数据集均显式传 `valid=0.0`。MELD 的 raw 训练池合入 114 个 dev Dialogue。IEMOCAP helper 的 0.1 分支能给出前 12 个 ID，但 IEMOCAP 训练 loader 忽略对应的训练 sampler，直接改参数也无法得到互斥训练和验证。 [官方 sampler 和 loaders](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L49-L108) · [公开训练与测试入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L717-L773)
3. **XP04 的 IEMOCAP 随机 10% 与官方 helper 不一致。** 两份验证清单只重叠 3 个，各有 9 个独有 ID。XP04 的 31 个 Test ID 与 `testVid` 同序。 [IEMOCAP ID 对照](IEMOCAP_DIALOGUE_SPLIT_COMPARISON.csv)
4. **MELD 可复现的发布数据是 1038 / 114 / 280。** XP04 与这三组 ID 一致。Table 1 的 Train 数多 1，Utterance 数 9989 / 1109 / 2610 全部匹配。训练 ID 60 在发布数据中无记录。 [MELD ID 对照](MELD_DIALOGUE_SPLIT_COMPARISON.csv)

## 固定划分建议

| 数据集 | 建议采用的标准 | 对外表述 |
| --- | --- | --- |
| MELD | 冻结官方 CSV 与 RoBERTa 共同验证的 Train 1038、Validation 114、Test 280，使用 `MELD.proposed_fixed_split` | 使用 MELD 发布数据的固定划分。说明 Table 1 对 Train 报告 1039，实际文件含 1038 个有效 Dialogue。保留原始 ID，留下编号 60 的空洞 |
| IEMOCAP | 冻结原 `trainVid` 的 120 个和 `testVid` 的 31 个。若老师要求作者逐 ID 复现，先取得作者确认的验证清单或论文跑次记录。若老师接受公开资料可复现方案，建议采用 RoBERTa 文件内的 108 / 12 / 31 作为固定 fallback，使用 `IEMOCAP.proposed_validation_fallback` | 使用 CMERC 发布特征包自带的 IEMOCAP 划分，符合从 120 个训练池 Dialogue 留出 10% 的数量要求。原论文运行的具体 Validation ID 未被确认 |

IEMOCAP fallback 选择发布包中直接保存的列表，三个角色互斥且有原始来源，避免依赖训练入口中未启用的 sampler。若老师仅要求延续 XP04 内部协议，也可冻结现有 seed1475 名单，并在稿件中明确标注随机留出。若老师要求 MELD 精确达到 1039 个 Train Dialogue，需要提供含第 1039 个有效 Dialogue 的权威版本或作者勘误方能核对。 [候选及证据清单](CANONICAL_SPLIT_MANIFEST.json)

确定协议后，按 Dialogue ID 保存有序的 Train / Validation / Test、源文件 SHA-256 与分组 SHA-256，所有 Seed 和对照共享同一名单。以 ID 清单作为数据入口契约，运行前检查两两互斥、来源覆盖、跨 split 重复及话语计数。训练链、监督特征抽取、课程难度、校准拟合及 checkpoint 选择按已声明的角色边界执行。Test 用于冻结选择后的最终评估。Protocol B 的历史轮转已让两套数据的固定 Test ID 进入某些训练、开发或校准折。若老师额外要求从未在本项目暴露的独立测试数据，需要另行取得预先冻结的独立评估队列。 [历史角色逐 ID 证据](HISTORICAL_EXPERIMENT_SPLIT_AUDIT.csv)

## 历史结果的处置

| 历史实验 | 对固定划分主结果的处理 |
| --- | --- |
| XP04 IEMOCAP | 若确认的标准 ID 与 seed1475 不同，涉及该划分的 baseline、CMERC 和依赖旧角色的 teacher／difficulty／校准需按新清单重新生成或训练。若老师明确接受现有 seed1475 为内部标准，划分本身无需重做 |
| XP04 MELD | 保留发布数据的 1038 / 114 / 280 标准时，三组 ID 已经吻合，单就划分审计无需重训。引用时附上 Table 1 差异及 XP04 的 Validation 选模协议 |
| Plan B 原始输入 Pilot | 保留为 Train 内部再划分、外层验证报告的单 Seed Pilot。若固定标准要求用完整 Train 训练、用标准 Validation 选模并报告 Test，需要重做受角色变化影响的监督文本微调、M³Net、difficulty 与 CMERC，再依冻结模型准备评估。两套数据均需复核 |
| MELD 首轮 Reliability Score | 保留为原始 Train 内部的独立评分诊断。若主实验要求固定三分，重新锁定基础模型和校准角色，重新拟合需要迁移的评分器或校准器。若将 score-fit 或 score-eval 加入基础训练角色，相关模型和推理产物需重做，原有评分可保留作探索证据 |
| Protocol B 五折五 Seed | 保留为自定义交叉验证结果。固定 holdout 主实验需用标准名单重新训练、选模及校准，现有 fold 权重不得作为该协议的训练结果。IEMOCAP fold5 的 Evaluation 与固定 Test 成员相同，但其余角色不同 |

本次只交付审计与候选清单。重新划分、重新训练或任何评分运行均未执行。 [完整审计与证据](ORIGINAL_PAPER_SPLIT_AUDIT.md)
