# IEMOCAP 官方视觉与 Canonical 特征对齐审计

全部 Train、Validation、Test 的 Dialogue ID 与发布 `iemocap_features_roberta.pkl` 中有序 `trainIds`、`validIds`、`testIds` 逐项一致。Train 与 Validation 的并集与原始 120 个训练池对话一致，Test 成员与原始 31 个对话一致。每组内部无重复，组间无交集，合计覆盖 151 个对话。12 个 Validation 使用已经冻结的列表，论文运行时的作者验证名单仍为未知。 [Canonical 协议](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

每条视觉向量先从官方槽位 5 和同一对话的槽位 0 建立 `(Dialogue ID, Utterance ID)` 映射，再按已签署的 Canonical 话语索引取值。7,433 条话语的 ID、M/F 说话人和从原始转录重读的时间与文本全部匹配。原始转录哈希与 V2 冻结索引一致。原始位置随向量保存，可恢复官方顺序。训练和比较使用 V2 冻结的时间顺序，C100、DenseFace、音频和文本共用同一序列。 [对齐实现](data.py) · [V2 签署清单](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json)

| 角色 | Dialogue / 话语 | 与发布话语顺序不同的对话 | 移动位置数 | C100 原生有效 | DenseFace 原生有效 | 共同视觉有效 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 108 / 5,163 | 46 | 176 | 4,845（93.84%） | 5,144（99.63%） | 4,837（93.69%） |
| Validation | 12 / 647 | 5 | 28 | 592（91.50%） | 645（99.69%） | 590（91.19%） |
| Test | 31 / 1,623 | 6 | 14 | 1,441（88.79%） | 1,565（96.43%） | 1,440（88.72%） |

共同有效由两个原生掩码逐位交集得到。使用共享观察条件时，两组的视觉有效位置完全一致，其余槽只屏蔽视觉贡献，维持全部话语和上下文。共享人群分数可另按共同有效位置与独立标签掩码的交集统计。完整角色指标按对应的评价配置使用原生视觉覆盖。 [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

准备加载器逐分片校验 SHA-256，复核全部键值与冻结 C100 掩码，分别返回原生及共同视觉有效位。两个视觉臂的文本、音频、话语顺序、`qmask`、`umask` 和监督标签均复用 V2。Test 结构检查仅使用官方身份、视觉值、说话人与原始转录；标签字段未被索引，派生视觉分片没有标签。所有 Test 标注访问归下游完整 Checkpoint 锁控制。 [V2 标签保护](../downstream_v2/DOWNSTREAM_INPUT_ADAPTER_AUDIT.md#test-访问隔离) · [本轮恢复入口](data.py)
