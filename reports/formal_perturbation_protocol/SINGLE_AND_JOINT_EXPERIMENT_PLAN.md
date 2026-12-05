# 两轮干扰实验与配对队列

本协议覆盖 IEMOCAP、MELD 的 Canonical Validation，沿用原 Validation-selected M³Net、CMERC 和 Seed 20261203–20261207。样本选择、强度、有效性规则和评分范围在运行前登记。每个编辑针对一个目标话语，冻结下游模型使用历史完整对话及批次前向。其他话语的模型响应可作为上下文诊断，主表只评分目标话语。 [协议决策](FINAL_PROTOCOL.md) · [原配对协议](../../paired_inference/validation_protocol.json)

## 第一轮 · 单模态

| 条件 | 主实验 | 辅助对照 |
| --- | --- | --- |
| T | Mild 形容词遮蔽，每个版本遮蔽一个合格词位 | Strong 遮蔽全部合格词位。强度比较单列确有额外词位的共同话语 |
| A | Pitch +1 与 −1 半音分别运行。Timbre 的共振峰比率为 1.05，独立运行 | Pitch 的较强正负方向和 Timbre 1.12 分别登记并报告 |
| V | 下半脸遮挡 20% 和 Gaussian Blur σ=2 独立运行 | 其他遮挡比例与模糊 σ 按固定条件单列 |

每次只替换登记的模态。文本对冻结字典可见且符合保护规则的 ADJ 生成原生 Fairseq 遮蔽输入。对同一句的多个有效 Mild 版本报告实际 K，话语内等权后再做队列汇总。音频需通过 Pitch/Timbre 原 QC。视觉复用原来的身份轨迹、时序和 64×64 灰度对齐裁剪，在冻结 DenseFace 前编辑像素，原视频容器和音轨保持原样。强度对照在该机制的共同有效及审核通过话语上成对计算。 [Text Pilot](../text_adjective_masking_pilot/FINAL_REPORT.md) · [Audio Pilot](../audio_pilot/FINAL_REPORT.md) · [Visual Pilot](../visual_pilot/FINAL_REPORT.md) · [详细参数](PERTURBATION_PARAMETERS.csv)

## 第二轮 · 联合干扰

登记一个音频机制和一个视觉机制作为每个组合的固定设置。可用组合从 Pitch 正负方向、Timbre、遮挡和模糊的主参数中分别构成。可先验收 `Mild × Pitch +1 × 遮挡 20%` 的技术用例。其他主设置须逐一通过同样的组装和审核。每个联合条件在同一目标话语替换对应的原始输入，非目标模态沿用同一 Clean 输入。

| 条件 | 同一话语的联合编辑 | 未编辑模态 |
| --- | --- | --- |
| TA | 一个文本版本及一个预登记音频版本 | 视觉 |
| TV | 一个文本版本及一个预登记视觉版本 | 音频 |
| AV | 一个预登记音频版本及一个预登记视觉版本 | 文本 |
| TAV | 一个文本版本、一个音频版本及一个视觉版本 | 无 |

每个组合沿用单模态的具体配方，逐个区分 Pitch 升降、Timbre、遮挡和模糊。联合配方的主比较对同一话语从已通过技术 QC 的版本中按预登记的稳定次序取得一组确定版本。版本选择依据为签名输入和固定参数，逐 Seed 复用同一物理输入。补充多版本分析按真实有效组成去重和计 K，既有 Pilot 交集只衡量组装候选覆盖。新增的联合编辑须整体接受双人审核，审核记录保留原标签、结果和拒绝原因。 [实际 K 与交集](K_COVERAGE_AUDIT.csv) · [数据准入审计](DATA_READINESS_AUDIT.md)

## 两类评价队列

1. **各条件全部有效队列。** T、A、V 以该机制已知标签、冻结模态有效及两端技术 QC 均通过的全部话语为分母。在 TA、TV、AV、TAV 中同时要求对应目标模态满足这些条件，再验证组合输出。保留由前置观测缺失、编辑无效、对齐失败及人工拒绝造成的排除计数。监督分析还要求当前编辑通过双人标签保持审核。
2. **三模态共同有效配对队列。** 对具体的参数组合，在相同 Canonical Validation roster 上求三个单模态有效集合的逐话语交集。再用可比较条件共同通过的最终 QC 和审核结果固定同一组目标，并给 Clean、T、A、V、TA、TV、AV 和 TAV 使用同一分母。同话语各条件保留相同标签、模型、Seed 和相应的原始版本。两两交集可另报，交集过小时只报告覆盖以及证据局限。不同机制间的物理强度分别报告。

历史代表设置 Mild / Pitch +1 / 遮挡 20% 的 T∩A∩V 签名归档中，IEMOCAP 只有 2 条、MELD 只有 1 条。该数字只对应这组单模态设置的共同话语。其他主设置的实测交集见本轮清单，正式联合运行的评价分母须在联合 QC 和审核完成后给出。 [历史配对证据](../cross_modal_pilot_consolidation/CROSS_MODAL_MATCHED.csv) · [本轮覆盖审计](K_COVERAGE_AUDIT.csv)

## 技术验收与运行顺序

- 对每个目标绑定 Dataset、Dialogue ID、Utterance ID 和 Source Utterance Index。两侧核对 Label、类别顺序、说话人、原时序、qmask、umask 与冻结模态可用性。以 Dataset × Model × Seed 复核 Checkpoint、配置、冻结 E1 的标识和 SHA-256。任一键缺失或冲突时保留拒绝记录和原因。
- 在本地绑定 Clean/Corrupted 输入哈希、强度、界定目标、各模态有效掩码、编辑后特征校验和与运行权重。只在已预登记的目标和依赖范围内允许特征变化，未编辑模态及范围外的特征必须逐位相同。IEMOCAP 文本、音频和视觉只替换目标行，MELD 文本和视觉也只替换目标行。视觉与音频同时编辑时，视觉轨迹取自 Clean 检测和匹配结果，沿用原采样时序。
- MELD 的 A、TA、AV 和 TAV 从原 6,373 维 ComParE 对话序列开始，只重新提取实际编辑话语的描述符。其他话语的描述符逐位复用。保留冻结 L2、MinMax、1,611 维坐标、右侧填充 33 步、原话语顺序和掩码，整体重算同一 Dialogue 的 BiGRU。该对话的其他有效音频特征可依上下文变化，须在台账中注明。原 MELD 音频诊断已按这一路径核对 3,160 个模型配对。 [音频逐层证据](../meld_audio_feature_diagnosis/MELD_LAYER_TRACE.md)
- 先对两库以 Seed 20261203 做新的小样本 Validation 合成验收，四种联合条件各留成功或拒绝回执。复用历史门槛，文本、音频、视觉 Clean 特征绝对差分别 ≤ 1e−4、2e−5、1e−5，log-softmax ≤ 5e−4，概率 ≤ 1e−4，Clean Top-1、回接键与掩码完全一致。两库首 Seed 验收后才能扩展到其余四个 Seed。模型输出检查概率有限且归一，保留两侧 logits 与 Softmax 的本地签名。 [容差依据](../../paired_inference/validation_protocol.json) · [配对约束与批次前向](../../paired_inference/pipeline.py)

历史通用验收在 IEMOCAP 的小样本通过 T/A/V/TAV。MELD 的 T/A 通过，早期容器级视频编辑使目标视觉失效，V/TAV 被拦截。后续单模态视觉 Pilot 验证了目前的 Clean 裁剪级路径。采用当前五种干扰配方的 TA/TV/AV/TAV 仍需以新样本进行端到端组装验收。本轮状态为技术设计完成、正式监督准入 `PENDING_HUMAN_REVIEW`。 [历史联合验收证据](../paired_inference_acceptance/ACCEPTANCE_EVIDENCE.json) · [后续视觉 QC](../visual_pilot/VISUAL_QC.md)
