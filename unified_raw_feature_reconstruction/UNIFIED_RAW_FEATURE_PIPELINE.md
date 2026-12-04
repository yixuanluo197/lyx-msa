# LYX 统一三模态原始输入管线

本方案冻结下一阶段的技术路线。目标是在每个数据集的同一特征空间内生成干净和修改后特征，并用同一组下游权重评估二者。两类输入共用提取入口、预处理、模型和缺失处理。CMERC 发布的预提取特征作为来源、接口和数值参考。正式配对的干净特征从已登记的原始输入生成。 [CMERC 发布说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#training) · [最终决定](FINAL_UNIFIED_RECONSTRUCTION_DECISION.md)

## 唯一主配方

| 数据集 | 话语文本 | 话语音频 | 话语视觉 |
|---|---|---|---|
| IEMOCAP | COSMIC Fairseq RoBERTa-Large 官方代码，独立六分类任务权重，四层 BOS `[4,1024]` | 话语 WAV → 固定 PCM → 标准 IS10 `[1582]` | 双栏目标演员脸和头肩 → 原生时序 Conv3D C100 `[100]` |
| MELD | COSMIC Fairseq RoBERTa-Large 官方代码，独立七分类任务权重，四层 BOS `[4,1024]` | 话语 WAV → IS13 ComParE 6373 → 冻结的 Train-only 标准化及 L2 选列 1611 → 匹配的上下文 BiGRU `[300]` | 话语片段 → 主动说话人匹配 → FER+ DenseNet-BC100 k12 → 原生池化 `[342]` |

两条音频和两条视觉优先复用可核验的 V2 冻结资产。两个文本任务迁移到 COSMIC 官方 Fairseq 入口，使用 Canonical 序列重建 binarized 数据，产出本项目的 `checkpoint_best.pt`。各链输出 float32，文本四层以提取顺序分别保留。CMERC 的 IEMOCAP 发布视觉坐标为 DenseFace 342，C100 属于基于 M³Net 论文 3D-CNN 方法的 LYX 重建表示。接口差异由选定配方显式声明。 [六链对照](OFFICIAL_CACHE_VS_RECONSTRUCTED_FEATURE_MATRIX.csv) · [历史 V2 六链验收](../extractor_reconstruction_v2/full_generation/V2_SIX_PIPELINE_FINAL_MATRIX.csv)

## 依赖与对齐

1. **身份与角色。** 以 `canonical_split_manifest.json` 的 SHA-256 `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2` 为准。IEMOCAP 固定 108／12／31 个对话与 5,163／647／1,623 条话语，MELD 固定 1,038／114／280 个对话与 9,989／1,109／2,610 条话语。分片按 `(dataset, role, dialogue_id, utterance_id, utterance_index)` 对齐，另保留原始说话人、原始序号和媒体起止。MELD 公开数据的 Train ID 60 空洞维持原状。统一原始输入流程使用冻结的时钟顺序，官方缓存保留其原始顺序，在比较时按 ID 关联。 [固定划分](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [官方缓存的原始顺序审计](../official_iemocap_reproduction/OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md)
2. **输入和监督各自固定。** 推理记录包括原始文本字节或媒体文件、SHA-256、媒体时间窗、Canonical 说话人和可选时间映射。训练标签及 `label_mask` 存在独立索引。IEMOCAP 的 52 条 Train／Validation `xxx` 原位保留并屏蔽六类监督。FER+ 使用其独立 Train 和 Validation。Test 只在冻结后进入特征前向，特征推理输入始终无情绪标签。 [V2 输入设计](../extractor_reconstruction_v2/full_generation/preflight.py) · [下游输入审计](../downstream_v2/DOWNSTREAM_INPUT_ADAPTER_AUDIT.md)
3. **资产冻结。** 每个配方记录上游提交、移植补丁、代码哈希、环境及设备、模型权重与训练收据、词表与字段顺序、工具与 include 文件、统计量、媒体配置、时间窗、检测阈值、聚合和失败原因。最终组合清单逐项存 SHA-256，并把配方版本和 Canonical 清单写入每个分片。内容变化需要重新登记配方，并在同一配方下重建两类输入的结果。 [V2 冻结资产清单](../extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json) · [V2 正式分片清单](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json)
4. **输出与消费。** 每条话语保留各模态 `valid`、`missing_reason`、输入摘要和输出行标识。无效行允许零占位，掩码始终随张量传入下游，独立于 `label_mask` 和 `umask`。缺失的话语保留原 ID 和上下文。评估记录干净和修改后的覆盖与缺失原因。处理后失去可用输入属于观测结果，由同一失败规则记录。 [分片接口](../extractor_reconstruction_v2/full_generation/store.py) · [缺失模态集成](../downstream_v2/MISSING_MODALITY_INTEGRATION_REPORT.md)

## 干净与修改后的同路径执行

未来入口以 `(Canonical key, input record, frozen recipe)` 为输入。配对清单声明输入版本，推理函数直接处理输入，不以版本名选择分支。干净记录指向签名源，修改记录指向独立媒体及新的 SHA-256，键、话语边界和说话人身份沿用原索引。变时长或变帧率时采用显式映射，将话语边界投到修改后的时钟。映射缺失、不可逆或覆盖不足的输入按冻结规则拒绝或标记失效。当前 V2 `preflight.py` 绑定历史干净 manifest 和媒体哈希。下一阶段在新目录增加经键验证的输入覆盖层，然后复用同一底层提取函数。 [V2 预检](../extractor_reconstruction_v2/full_generation/preflight.py) · [历史全量生成](../extractor_reconstruction_v2/full_generation/V2_FEATURE_GENERATION_REPORT.md)

| 提取器依赖 | 输入变化后重算边界 |
|---|---|
| COSMIC 文本 | 单话语。两边保持 tokenizer、截断和句序。固定批分组便于重复性核验。 |
| IEMOCAP IS10 | 单话语 WAV 或其明确定位的片段。两个版本都经同一解码与字段检查。 |
| MELD 音频 | 先重算变化话语的 ComParE 描述符，再以前后向 BiGRU 重跑整个对话。其余话语的上下文输出也可能改变。 |
| IEMOCAP C100 | 重新解码、定位、裁剪和聚合覆盖该媒体的全部受影响话语。跟踪依赖段的缓存键包含其完整输入。 |
| MELD DenseNet | 视频帧、视频的同步音轨、候选跟踪及角色证据都属于视觉输入。同步音轨变化时，即使画面不变也要重跑匹配。只替换音频分支的独立 WAV 且视频及同步音轨字节未变时，视觉产物可沿用内容匹配的缓存。 |

MELD 历史 V2 大部分声学输入来自已经切好的 MP4 话语片段。未来 WAV 配对先用冻结解码约定为该片段登记干净 WAV，再从该 WAV 派生修改后版本。两边从同一 WAV 输入阶段进入冻结前端。迁移时用内容相同的 WAV 核对它与原 MP4 路径的规范化 PCM、字段顺序和对话输出，复核结果随新配方封存。 [MELD 音频路线](MELD_AUDIO_RECONSTRUCTION_PLAN.md)

缓存按**全部有效输入摘要＋配方摘要**检索。两个摘要保持一致时，已有中间张量才可以复用。C100 历史 Train／Validation 复用过已验收的像素缓存，未来配对验收须包含一次从原始媒体独立解码的重复路径。MELD 音频的缓存键还需覆盖整段对话的顺序、所有描述符和 mask。 [C100 批量入口](../extractor_reconstruction_v2/full_generation/iemocap_visual/generate.py) · [MELD 音频批量入口](../extractor_reconstruction_v2/full_generation/audio/generate.py) · [MELD 视频输入入口](../extractor_reconstruction_v2/full_generation/meld_visual/raw.py)

## 下一阶段的验收顺序

1. **核对来源、划分和运行环境。** 固定 COSMIC 和 Fairseq 源码，重建 binarized Train／Validation 并逐 ID 核验。对四条计划复用的 V2 链，重验冻结清单、依赖环境和输入契约。未通过身份核验的权重或脚本继续标记为待验收。
2. **先冻结再比对。** 仅用允许的 Train 拟合，Validation 选 checkpoint。冻结后，用同一入口在 Train／Validation 固定样本做干净前向和内容相同的独立重复，覆盖边界长度、缺失、多人脸和上下文。核对实际 shape、dtype、有限值、顺序、掩码和源哈希。历史 V2 重复使用逐字节相等。不同后端如需浮点容差，应在跑分前声明并保留超差样本。
3. **做发布参考核对与同入口测试。** 只在 Train／Validation 按 ID 取发布参考。可对齐的特征逐层或逐字段报告 MAE、RMSE、最大绝对误差和余弦。不同原生坐标用覆盖、形状和固定诊断探针核对。验证来源替换后仍走同一计算路径，确保字节、时间映射和上下文依赖能使缓存准确失效。发布缓存集中在独立的核验入口。 [历史干净特征审计](../audits/cmerc_feature_extractor_20261129/CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)
4. **建立新干净基线。** 六链验收后，用同一冻结配方生成完整干净分片。在新空间训练和选定 M³Net、CMERC，CMERC 从对应的新 M³Net 重算 Train 难度。干净与修改后特征都输入这一对下游冻结模型。最终文本权重或特征空间改变时，用新空间的检查点，并保存版本对应关系。Test 在提取器、评价规则及模型选型冻结后进入正式流程。

本轮完成资产审计与路线设计。统一入口、COSMIC 任务权重和全流程配对验收留待后续实施。
