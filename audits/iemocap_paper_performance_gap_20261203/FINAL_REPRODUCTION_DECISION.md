# IEMOCAP 复现决策

**状态：LYX V2 是可复现的重建基线。CMERC 论文 Table 4 的 IEMOCAP 性能尚未复现。** 本轮保留了固定划分、三种子权重和已锁定 Test 结果，仅做了源码核对、冻结前向、梯度诊断及轻量 Train-only 特征探针。 [主报告](IEMOCAP_PAPER_PERFORMANCE_GAP.md)

| 问题 | 决策 |
|---|---|
| 11–13 个百分点最可能来自哪里？ | 视觉表示变化有最强的直接证据，固定掩码下的三模态 Ridge 单换发布视觉改善 +6.46 个百分点。公开入口与 Canonical 的训练池、选模、批处理和时间顺序也有差异。作者实际运行记录未知，剩余差距无法定量分摊。 |
| V2 哪些特征最值得审查？ | 先对照发布 DenseFace 342 与 C100，再核验 IS10 的数值尺度及提取参数。Train 估计的 1,582 列配对全部处于同索引，暂不调整列序。文本优先核验对照时的逐层 BN 和 padding 语义；RoBERTa 目前没有证据支持因论文差距而重新训练。 |
| M³Net 严格按官方架构吗？ | GRU、说话人嵌入、高低频图、融合主干、学习率、Adam、权重衰减、类权 NLL 和 80 轮预算有官方依据。V2 采用 100 维视觉输入、显式缺失图、observed BN、packed GRU 和不同批次顺序。应注明 `V2 mask-aware M³Net`。 |
| CMERC 训练机制正确吗？ | 同 Seed 新 M³Net 对 Train 重算难度，课程、原始五路、HSCL 和置信约束均生效。V2 的均值排除 padding 和缺失、课程子集会重排，对比基线的文本 Padding 路径也有差异。最佳权重 Train 快照中，按正式系数加权的置信约束梯度为分类梯度的 9.1–15.3 倍，HSCL 仍有非零梯度。采用发布算法的重建适配，不能把 +0.73 个百分点当成严格的原版增益复现。 |
| 是否需要重建某个模态？ | 如果目标是复现 Table 4，下一项证据应来自 Canonical Train／Validation 上的 DenseFace 发布特征受控对照。发布缓存本身可作为参考，不依赖重新训练视觉编码器。只有需要从原视频生成同类特征时，才进一步恢复 DenseFace 提取器和训练权重。当前没有证据支持立刻重训音频或文本提取器。 |
| 哪些可保留为 LYX 重建差异？ | 固定 Canonical 划分、Validation 独立选模、真实时间顺序、`xxx` 标签掩码、按观测屏蔽缺失模态及独立保留 C100 方法均有合理用途。若未来单独估计 CMERC 的损失增益，两模型应共享文本 Padding 策略，并明确记录课程遍历和替换均值规则。 |

后续对照建议把发布视觉与 C100 放在同一 Train／Validation 成员、相同缺失规则和同一训练协议下，第一组只换视觉；另用固定视觉检查 Padding 与课程。任何新的正式训练应作为单独实验版本，已有 `28e868e` 结果可继续用于 LYX V2 的内部配对比较。 [逐模块审计](M3NET_IMPLEMENTATION_AUDIT.md) · [CMERC 损失检查](CMERC_LOSS_DIAGNOSTIC.md) · [受控特征替换](IEMOCAP_REFERENCE_FEATURE_SWAP_VALIDATION.csv)
