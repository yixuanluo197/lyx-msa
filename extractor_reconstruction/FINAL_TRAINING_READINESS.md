# M³Net / CMERC 正式训练数据就绪

**READY_FOR_M3NET_CMERC_TRAINING**

IEMOCAP 和 MELD 的六条提取链均已冻结。18 个正式分片和相应收据完整，21,141 条话语通过 Canonical、时序、三模态对齐、维度、有限值、缺失与 SHA-256 检查。正式权重和稳定批次的复验通过。该状态适用于使用下述 LYX 输入协议的下一阶段正式训练。 [六条链完成表](SIX_PIPELINE_COMPLETION_MATRIX.csv) · [生成报告](FEATURE_GENERATION_REPORT.md) · [特征清单](FEATURE_MANIFEST.json)

## 训练入口使用约定

1. 从实验环境的正式 `features_reconstructed/` 用 `feature_store.load_dialogues()` 读取三个模态，再用 `training_batch.collate_reconstructed()` 组装模型输入。四个文本张量、音频、视觉和说话人 `qmask` 为时间优先，`umask` 为批次优先。已用全部 1,583 个正式对话验证批次结构。 [加载器](feature_store.py) · [LYX 批适配器](training_batch.py)
2. 单个模态缺失时保留话语和完整上下文，向原模型前向提供经校验的该模态零占位。适配器同时为日志和检查保留 `modality_valid` 及逐话语 `missing_reason`，`umask` 只区分真实话语和 padding。带偏置的投影层可把零输入变为非零，零占位属于 LYX 输入协议。 [缺失模态审计](MISSING_MODALITY_AUDIT.md)
3. IEMOCAP 的 51 条 Train 和 1 条 Validation 未知标签仍参与上下文。进入监督损失、类索引、其他依赖标签的项及指标前，按展平后的 `supervised_rows` 保留已知行，再与 `known_targets` 配对。MELD 的天然缺失行仍可使用其已知情绪标签。Test 批次只提供推理字段。

原版 M³Net/CMERC 的训练入口默认读取发布者的特征文件。下一阶段训练入口须调用上述批适配器并应用监督行掩码。本轮提交验证了输入适配和标签边界。两个模型的训练、干扰、E0/E1 和置信度评分属于后续阶段。

## 覆盖范围与解释

视觉 Train/Validation 有效率为 IEMOCAP **88.50% / 82.53%**、MELD **69.53% / 68.62%**。MELD 两个非 Test 划分各有一条原始媒体缺失，因此同一条话语的音频和视觉均使用有标记的零占位。视觉覆盖率衡量冻结规则的接受情况，逐话语说话人匹配准确率需要独立标注。该输入使用重建权重及替代视觉特征空间。 [正式冻结](EXTRACTOR_FINAL_FREEZE_REPORT.md) · [视觉匹配证据](MISSING_MODALITY_AUDIT.md)
