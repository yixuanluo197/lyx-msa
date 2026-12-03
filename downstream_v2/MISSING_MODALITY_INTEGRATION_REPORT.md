# V2 缺失模态集成

下游数据入口核验 `ccee80b` 的冻结特征清单，在 MELD、IEMOCAP 各划分中保留全部对话和话语。MELD Train 及 Validation 各有一处音频也缺失，适配路径同时处理它和视觉缺失。IEMOCAP 沿用同一有效性处理，视觉宽度取 C100 输出的 100。MELD 视觉宽度为 342。V2 的受保护 Test 视觉有效率取自已冻结结构清单。[V2 缺失模态清单](../extractor_reconstruction_v2/full_generation/V2_MISSING_MODALITY_AUDIT.md) · [输入接口](DOWNSTREAM_INPUT_ADAPTER_AUDIT.md)

- 特征通过 `modality_valid` 表示观测状态，缺失原因留在元数据。无效输入被屏蔽，图邻接、消息聚合和融合中均没有该观察的贡献。同话语的其他模态仍可用于分类。
- `umask` 保留对话中的所有真实话语，`qmask` 保留原说话人，`label_mask` 独立用于类别及 CMERC 辅助监督。特征有效性的变化无需变更话语 ID 或序号。
- 图适配使用发布实现的两种图卷积及参数，比照原始模型保留分类头。公开模型文件继续作为原始参照。复现实验报告需保留原方法与 LYX 有效性适配的版本关系。

专项 CPU 验收中，原始代码将无效视觉变成非零分类输入并产生图边。适配后对应输入扰动对 logits 的影响、该模态的反向梯度以及融合块均为精确 0。同一夹具上仍观察到有效视觉影响本话语和邻话语。测试还覆盖无标签行及两模态缺失。[原始路径](MELD_MISSING_MODALITY_CODE_AUDIT.md) · [适配说明](MELD_ADAPTER_FIX_REPORT.md) · [运行收据](MELD_MASK_SMOKE_RECEIPT.json)
