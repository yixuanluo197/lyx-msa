# LYX E2 研究设计建议

建议首先研究 **干扰后预测正确性的配对估计（目标 B）**。当前音频和视觉固定条件各有一个有效编辑，文本的独立版本数因话语而异。目标 B 可以利用已有的一对 Clean/Corrupted 预测验证行为指标的增量价值，也能直接检验翻转后仍高置信的预测是否可靠。Clean 预测正确性校准（目标 A）保留为独立的 CaliDist 对照。两项都需要按各自的校准对象评价，本轮只提出设计。 [文本 Pilot](../text_adjective_masking_pilot/FINAL_REPORT.md) · [音频 Pilot](../audio_pilot/FINAL_REPORT.md) · [视觉 Pilot](../visual_pilot/FINAL_REPORT.md)

文本 Pilot 在去重后的形容词遮蔽配对中记录了 99 次翻转后置信度上升。视觉 Pilot 有 586 对保持 Top-1 却出现至少 0.001 nats 的 JS。MELD Pitch/Timbre 的下游 Top-1 多数保持，逐层追踪仍能看到输入、嵌入和概率变化。这些例子分别说明何时需要区分翻转后的可靠性，以及何时需要利用完整概率补充 Top-1。 [文本结果](../text_adjective_masking_pilot/FINAL_REPORT.md) · [视觉结果](../visual_pilot/FINAL_REPORT.md) · [MELD 音频诊断](../meld_audio_feature_diagnosis/FINAL_DECISION.md)

## 两个目标

设 `p₀` 为 Clean 的完整 Softmax，`ŷ₀` 为其 Top-1 类别，`c₀ = max(p₀)`。对通过质量与标签保持审核的某个干扰编辑 `j`，以 `pⱼ`、`ŷⱼ`、`cⱼ = max(pⱼ)` 记录同一冻结模型的响应。真实情绪类别记为 `y`。

| 项目 | A · CaliDist 式 Clean 校准 | B · 干扰后预测可靠性 |
| --- | --- | --- |
| 推理输入 | `c₀` 与同一话语、同一冻结检查点、预定义扰动机制下 K 个不同且通过 QC 的响应 | `cⱼ` 与相应的 `p₀, pⱼ` 所得的配对行为。每个有效编辑提供一个估计对象 |
| 正确性标签 | `r₀ = 1[ŷ₀ = y]` | `rⱼ = 1[ŷⱼ = y]`，沿用真实标签需要双人确认标签保持 |
| 校准对象 | Clean Top-1 的正确概率 `q₀` | 当前 Corrupted Top-1 的正确概率 `qⱼ` |
| 样本与比较 | 一条话语一个被校准的 Clean 预测。对照 `c₀`、冻结 E1 的 Clean 输出和 CaliDist 式 `μ, δ` | 同一话语的多次编辑共同进入一个 Dialogue 分组。用同一批 Corrupted 预测比较 `cⱼ`、冻结 E1 的迁移输出和配对估计 |
| 应用场景 | 对未修改的原预测做扰动探查，再报告它的可靠性 | 有可信 Clean 参考的配对研究。若部署时只有 Corrupted 输入，需另评仅使用 Corrupted 输出的方案 |

CaliDist §3.3 从一条 Clean 预测出发，使用扰动响应缩放其原始置信度。论文定义 `μ = meanⱼ(1[ŷⱼ ≠ ŷ₀] × cⱼ)`、`δ = |c₀ − meanⱼ(cⱼ)|`，并从这两个量构造可靠性分数与置信度缩放。绝对值在计算扰动置信度均值之后取。目标 B 的监督对象是 `ŷⱼ`，即使 `cⱼ > c₀` 或预测翻转，各编辑也各自使用 `rⱼ`。两个目标记录的情绪 Top-1 都来自冻结模型。 [CaliDist 论文](https://proceedings.mlr.press/v306/jawad26a.html) · [§3.3 及 Appendix J.2 全文](https://arxiv.org/html/2606.05799v1#S3.SS3)

## 目标 B 的首轮检验

1. 先比较仅以 `cⱼ` 为输入的单变量校准与增加一个行为指标后的表现。预先限定候选，优先验证原预测类概率下降和 JS。翻转率用于解释离散决策变化，`μ, δ` 留作 CaliDist 对照。方向性下降定义为 `p₀[ŷ₀] − pⱼ[ŷ₀]`，保留符号。JS 使用完整概率。候选取舍以相同分组上的增量表现为依据。
2. 冻结 E1 继续独立报告。同一 Dataset × Model × Seed 的冻结 E1 可分别输入 `c₀` 或 `cⱼ`，后者检验 Clean 校准映射对干扰的迁移。E2 从原始置信度及候选行为开始。当前 E1 已在完整 Clean Validation 拟合，因此同一 Validation 上的固定 E1 仅提供历史迁移参照。增量价值的主比较使用完全相同的 Dialogue 外折、训练样本和评价样本来比较目标匹配的置信度单变量基线与行为候选。 [Clean-E1 固定协议](../../confidence_calibration/clean_e1/protocol.json)
3. 未来按 Canonical Validation 的 Dialogue 做外层分组留出。相同 Dialogue 的 Clean、全部编辑和各 Seed 预测跟随同一个分组。行为筛选及正则设置只能在外层训练部分按 Dialogue 完成。数据太少或某折只含一种正确性标签时，记录缺失和实际分母。后续独立评估应在方案冻结并得到授权后执行。
4. 主结果报告二元 Brier 和 log loss 并给出同话语或同 Dialogue 的配对差，用可靠性图、ECE 和风险–覆盖曲线辅助解释，同时保留 AUROC/AUPRC 的区分表现。各 Seed 分开计算，推断时以 Dialogue 为聚类单位并保留同一话语各版本的依赖。只有跨 Dialogue 持出和五 Seed 结果共同支持时，才考虑确定 E2 输入。

## 正式扰动协议

- 冻结身份键 `Dataset × Dialogue ID × Utterance ID`、下游检查点、单模态编辑方式、质量阈值和强度。强度建议从文本 Mild、Pitch 的正负方向各自预设级别、视觉 σ=2 和 20% 遮挡开始审核。Strong、Timbre 和更强视觉设置的语义保持与可用覆盖另行记录。
- 对所有进入监督比较的编辑做双人独立标签保持审核。保留拒绝原因、实际覆盖率和审核分母。MELD 音频记录目标话语与对话 BiGRU 上下文的区别，主要正确性估计仍以目标话语为单位。人工双人审核状态仍为 `PENDING_HUMAN_REVIEW`。
- 模态内报告各自通过 QC 的适用人群。需要比较模态时，从确证同一话语的交集重算结果，每话语等权并报告交集大小与筛除数量。使用共同话语可以控制样本组成，跨模态强度依然没有共同物理单位。
- 目标 A 的 K 按同一固定条件下、同一冻结检查点的不同有效物理输入计数，先审计可生成率、独特性和标签保持。模型 Seed 以及不同强度属于各自的实验因素。文本按实际 K 分层，音频和视觉固定条件当前只能描述 K=1。重复版本无需补齐，汇报每个实际 K 的条件与分母。对于未来多版本条件，同话语内先聚合，避免高 K 话语主导结果。
