# LYX V2 正式训练数据就绪判定

`READY_FOR_M3NET_CMERC_TRAINING`。两套数据、三个模态、三个角色的 18 个分片均已生成并通过正式数据验收。

两条文本均按固定顺序输出四层 1024。IEMOCAP 的音频为 1582、视觉为 C100 的 100，MELD 的音频为 300、视觉为 342。IEMOCAP C100 使用独立原生视觉输入配置，原发布模型的视觉权重和 342 维接口需与对应特征空间配套。 [六条链矩阵](V2_SIX_PIPELINE_FINAL_MATRIX.csv)

训练数据加载入口校验发布状态、每个分片的哈希、ID 和掩码。模型接入时按数据集配置视觉输入宽度，使用明确的模态有效标记，并让未知情绪的监督掩码为 false。Test 标签保持封存。 [训练数据加载入口](training_inputs.py) · [缺失模态审计](V2_MISSING_MODALITY_AUDIT.md)

已用正式分片实读两个数据集的六个数据角色，覆盖 21,141 条话语。加载 Test 时设置监督读取器为调用即失败，遍历成功且任何记录均不含标签。IEMOCAP Train／Validation 的 52 条未知情绪话语仍在原位置。在包含缺失视觉的 1,497 个对话中，无掩码密集读取均触发拒绝。

本轮验收限于冻结前向和数据接口，完整下游模型训练、干扰实验和 E0／E1 拟合未执行。 [生成报告](V2_FEATURE_GENERATION_REPORT.md) · [最终发布清单](V2_FEATURE_MANIFEST.json)
