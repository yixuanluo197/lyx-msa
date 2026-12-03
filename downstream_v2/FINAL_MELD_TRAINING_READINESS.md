# MELD 缺失模态专项训练入口验收

**结论：MELD 缺失模态代码专项验收通过。** 两套适配模型均通过四种合成输入及 Canonical Train、Validation 各两条真实对话的前向、反向、概率与顺序检查。无效视觉在投影或分类前融合各适用位置为精确 0，且其数值对有效话语的 logits 无影响。有效视觉仍能影响本话语及同对话邻话语。未知目标的数值变化未影响分类或 CMERC 排序和对比损失。[Mask 传播](MELD_MASK_PROPAGATION_TEST.md) · [融合测试](MELD_FUSION_BEHAVIOR_TEST.md) · [运行收据](MELD_MASK_SMOKE_RECEIPT.json)

MELD 的 M³Net 和 CMERC 各三个 Seed 已完成正式训练和最终评价。Canonical Train、Validation、Test 分别保留 9,989、1,109、2,610 条话语，视觉有效率分别为 40.16%、40.13%、39.62%。六个 MELD 最佳检查点均按 Validation Weighted-F1 选定，并与 IEMOCAP 的六个检查点一并锁定后才读取 Test 标签。MELD 的每个 CMERC Seed 使用同 Seed 新 M³Net 重算的 Train 难度。 [正式下游协议](protocol.json) · [M³Net 训练报告](M3NET_TRAINING_REPORT.md) · [CMERC 训练报告](CMERC_TRAINING_REPORT.md) · [最终结果](FINAL_BASELINE_COMPARISON.md)
