# Validation 数据与干扰实验准入审计

**技术协议可用。正式干扰监督准入为 `PENDING_HUMAN_REVIEW`。** 本轮采用只读核验，核对已有的输入、签名特征、归档预测与历史验收结果。当前联合配方仍须完成实际端到端验收。 [来源版本、SHA-256 与核验结果](DATA_SOURCE_MANIFEST.json)

## 当前原始数据与冻结模型

| 项目 | IEMOCAP | MELD |
| --- | ---: | ---: |
| Canonical Validation Dialogue / 话语 | 12 / 647 | 114 / 1,109 |
| 转写与标签来源已核验的话语 | 647 | 1,109 |
| 已知标签话语 | 646 | 1,109 |
| 原始音频路径存在的话语 | 647 | 1,108 |
| 原始视频路径存在的话语 | 647 | 1,108 |
| 可见 ADJ、冻结文本有效且已知标签 | 240 | 329 |
| 原音频存在、冻结音频有效且已知标签 | 646 | 1,108 |
| 原视频存在、冻结下游视觉共同有效且已知标签 | 600 | 421 |
| 三种编辑前先决条件同时满足 | 225 条 / 12 Dialogue | 156 条 / 70 Dialogue |

1,792 个不同原始文件的字节 SHA-256 与签名 Validation 原始清单一致。IEMOCAP 的 647 条来自 12 个对话视频。MELD 有一个缺少原媒体的登记话语，音视频掩码沿用冻结记录。IEMOCAP 有一条未知标签，它可以计入全库形容词统计，不能进入监督，也未计入上表的 240 条。三模态编辑前先决条件交集仅表示可以进入后续筛查的上界。Pitch/Timbre 声学 QC、联合前向和双人审核会进一步影响实际可用样本。 [原始文件与编解码链回执](DATA_SOURCE_MANIFEST.json) · [原始文本 Validation 审计](../text_adjective_masking_pilot/VALIDATION_DATA_AND_PROTOCOL.md) · [视觉覆盖证据](../visual_pilot/VISUAL_QC.md)

- 核验两库全部文本 4×1024、音频 1,582/300、视觉 342 的冻结 Validation 连接。原始转写、说话人、Canonical 顺序、Source Utterance Index 和已知标签掩码吻合。IEMOCAP 28 行和 MELD 8 行的原始源索引与 Canonical 排位不同，连接通过键完成。
- 两库各两个模型、五 Seed 共 **20** 个 Checkpoint、配置、选模记录、Validation 预测及 E1 绑定完整。COSMIC 两个 `checkpoint_best.pt` 在原服务器比对 SHA-256。IEMOCAP 的 IS10 Z-score、DenseFace 工件与 MELD 的 L2、MinMax、BiGRU、DenseFace/匹配器配置以及原 OpenSMILE/FFmpeg/Praat 文件均核验。MELD 音频保留 Train-only Scaler。
- 已有核心 Pilot 预测归档签名、物理编辑版本、真实标签及源索引一致。覆盖 2,330 条文本逻辑记录、6,590 条 Pitch/Timbre 记录和 6,000 条视觉记录，五 Seed 两模型都完整。文本逻辑记录含 Mild/Strong 共享输入，两条件汇报时保留，物理版本计数时去重。原冻结文本编码器入口已拒绝同话语的重复模型 token 序列。历史音频 12/50 个 IEMOCAP/MELD Dialogue 特征归档，以及两库文本特征、视觉裁剪和编辑特征归档的签名也已复核。 [既有回执与源文件哈希](DATA_SOURCE_MANIFEST.json)

## 单模态、配对与联合处理

| 项目 | 验收状态 | 依据或剩余步骤 |
| --- | --- | --- |
| 单模态编辑与特征链 | 已有有效样本通过 | Text 只替换 ADJ 对齐的 Token，音频使用相同冻结前端，视觉在冻结匹配后的裁剪像素上编辑。三轮已有五 Seed 单模态配对结果 |
| MELD 音频完整 Dialogue BiGRU | 历史重放通过 | 316 个 Pitch/Timbre 编辑的 3,160 个模型配对已逐层验证。仅目标重提 6,373 维 ComParE，其他描述符复用。沿冻结 1,611 坐标、MinMax、33 步右填充完整重算整个 Dialogue，3,563 个有效同行位置出现可测变化 |
| Clean/Corrupted 接口 | 历史单模态通过，组合装配约束可验证 | 三轮复用同一冻结 Clean 参照。当前合成数组回归覆盖两个音频依赖口径下的 TA/TV/AV/TAV，验证有效性、依赖范围和非目标模态隔离 |
| 当前五种配方的实际联合前向 | 待 Validation 小样本验收 | 早期 IEMOCAP 的 TAV 使用历史配方通过，早期 MELD 容器级视频 V/TAV 因目标视觉失效被拦截。后续视觉单模态使用冻结 Clean 裁剪路径通过。须对当前组合逐项验证后再扩大队列 |
| 标签保持性 | `PENDING_HUMAN_REVIEW` | 见下表。联合编辑需要自己的审核记录 |

原接口与本轮装配共 19 项测试通过。联合装配测试使用构造的特征数组，配方的真实输入生成、联合特征抽取和模型前向属于后续小样本验收。本轮不根据已有模型冲击来筛样本或调强度。 [音频诊断与归档复算](../meld_audio_feature_diagnosis/MELD_LAYER_TRACE.md) · [冻结配对实现](../../paired_inference/pipeline.py) · [联合执行要求](SINGLE_AND_JOINT_EXPERIMENT_PLAN.md)

## 现有组件交集

以下表按同一 Dataset、Dialogue ID、Utterance ID、Source Utterance Index 匹配，再核对原标签和对应 Seed 的模型。它展示各条件单模态历史归档中已有同话语组件的数量。联合技术 QC 与联合 K 暂无观测值。

| 组件组合 | IEMOCAP | MELD |
| --- | ---: | ---: |
| Mild + Pitch +1 或 −1 | 各 9 | 各 4 |
| Mild + Timbre 1.05 | 4 | 1 |
| Mild + 遮挡 20% 或模糊 σ=2 | 各 7 | 各 5 |
| Pitch +1 或 −1 + 任一主视觉条件 | 各 9 | 各 8 |
| Timbre 1.05 + 任一主视觉条件 | 各 5 | 各 2 |
| Mild + 任一主 Pitch 方向 + 任一主视觉条件 | 各 2 | 各 1 |
| Mild + Timbre 1.05 + 任一主视觉条件 | 各 1 | 各 1 |

当前真实组件交集可供小样本技术用例，能够进入同队列正式评价的交集仍需以联合 QC 和双人审核结果重新生成。225 / 156 是全 Validation 的编辑前先决条件交集，扩大正式共同样本时应从这类预登记队列出发。 [完整交集与 K 区分](K_COVERAGE_AUDIT.csv)

## 人工审核与泄漏控制

| 核心干扰 | IEMOCAP 前端通过的物理版本 | MELD 前端通过的物理版本 | 双人审核均已作答 |
| --- | ---: | ---: | ---: |
| Mild/Strong 形容词遮蔽，物理去重 | 85 | 73 | 0 |
| Pitch/Timbre，全部已有主辅频档 | 343 | 316 | 0 |
| 遮挡/模糊，全部已有主辅强度 | 300 | 300 | 0 |
| 当前正式联合编辑 | 暂无已生成版本 | 暂无已生成版本 | 0 |

两库的 1,417 个客观 QC 通过核心物理版本均可供后续双人审核，当前可进入正式干扰监督训练的版本为 0。文本检查保留否定、程度和场景语义。音频逐条核验可辨认、音色或音高改动合理和情绪未反转。视觉核验原轨迹确属目标说话人及实际遮挡/模糊的语义合理性。联合编辑评估整个组合。分歧及不确定案例保持待决，人工审核时隐藏模型结果和置信度。 [审核设计与范围](FINAL_PROTOCOL.md)

- **标签和索引。** 只用原 Validation 标签核对身份与监督掩码。任何未知、错位、审核拒绝或审核缺失都记录排除原因。语句两端保持同一 label identity。禁止用模型预测或置信度判断标签是否保持。
- **缓存与掩码。** 以输入哈希、完整 Dialogue、模态条件与冻结版本标记特征缓存。MELD 音频修改会使整个 Dialogue 的音频上下文缓存失效。固定画面匹配先在 Clean 上绑定，视觉编辑时禁止借用 Audio 编辑后的轨迹。无效模态继续使用冻结掩码，避免把占位向量当作有效观测。
- **分组和拟合。** 同一 Dialogue 下的 Clean、各版本、两模型与五 Seed 的记录保留同一折。评估候选共享行及训练/评价分母。拟合器尺度、正则和任何特征选择只能使用外层训练部分。E1 曾在完整 Clean Validation 拟合，独立作为历史/迁移参照。测试集保持封存。 [E2 分组与评价](E2_METRIC_AND_VALIDATION_PROTOCOL.md)

复算入口为 `python -B -m reports.formal_perturbation_protocol.audit_readiness`，使用项目既有 PyTorch 环境。可用 `--remote-cosmic-sha` 提供从原服务器只读复核的两套冻结 COSMIC 权重摘要。公开提交仅含聚合计数、报告、脚本、测试和来源哈希。 [来源清单](DATA_SOURCE_MANIFEST.json)
