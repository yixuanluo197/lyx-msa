# 正式特征缺失模态与说话人匹配审计

正式分片共 18 份。逐份校验 SHA-256、Canonical 行键和顺序、float32、特征形状、有限值、缺失原因和无效行零占位，全部通过。说话人匹配和覆盖率统计只使用 Train 与 Validation。Test 仅核验分片与无标签清单结构，IEMOCAP 为 31 个对话和 1,623 行，MELD 为 280 个对话和 2,610 行。未使用 Test 标签。

## 模态覆盖

下表的分母是相应集合的全部正式话语。Train 和 Validation 中，每个无效模态行都全零且有明确原因，所有有效模态行至少有一个非零坐标。

| 数据集 | 集合 | 对话 | 话语 | 文本有效 | 音频有效 | 视觉有效 | 视觉缺失 | 三模态均有效 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | Train | 108 | 5,163 | 5,163 | 5,163 | 4,569 | 594（11.51%） | 4,569 |
| IEMOCAP | Validation | 12 | 647 | 647 | 647 | 534 | 113（17.47%） | 534 |
| MELD | Train | 1,038 | 9,989 | 9,989 | 9,988 | 6,945 | 3,044（30.47%） | 6,945 |
| MELD | Validation | 114 | 1,109 | 1,109 | 1,108 | 761 | 348（31.38%） | 761 |

MELD 的两条音频缺失同时缺视频。Train 是 Canonical 对话 125 的话语 3，Validation 是 Canonical 对话 1149（原 Dev 对话 110）的第 7 号话语。音频原因是 `missing_audio_source`，视觉原因是 `MISSING_VIDEO`，两行均有文本。Train 有 39/1,038 个 MELD 对话无任一有效视觉行，Validation 有 4/114 个。IEMOCAP 的每个 Train 和 Validation 对话都有至少一条有效视觉行。

### 视觉缺失原因

| 数据集 | 回执原因 | Train | Validation |
| --- | --- | ---: | ---: |
| IEMOCAP | `IEMOCAP_TARGET_PANEL_NO_STABLE_FACE` | 222 | 42 |
| IEMOCAP | `IEMOCAP_TARGET_PANEL_AMBIGUOUS` | 372 | 71 |
| MELD | `MULTI_FACE_NO_SYNCHRONY` | 1,681 | 187 |
| MELD | `MULTI_FACE_AMBIGUOUS` | 735 | 82 |
| MELD | `NO_STABLE_FACE` | 442 | 56 |
| MELD | `SINGLE_FACE_WITHOUT_SPEECH_MOTION` | 121 | 15 |
| MELD | `NO_DETECTED_FACE` | 64 | 7 |
| MELD | `MISSING_VIDEO` | 1 | 1 |

## IEMOCAP 双机位与话语说话人

USC 发布说明和数据包 README 确认每段对话只有一名演员佩戴动捕标记。对话 ID 中的 F/M 指标记佩戴者，话语 ID 后缀中的 F/M 指该话语的说话人。LYX 在 Canonical Train 中对 Session1–4 的两种佩戴角色各抽取一个对话，8 个对话共 24 帧均观察到佩戴者位于左栏。冻结规则先校验中缝，再将佩戴者匹配到左栏、另一位匹配到右栏。 [USC 发布说明](https://sail.usc.edu/iemocap/iemocap_release.htm) · [IEMOCAP 论文第 4 节](https://sail.usc.edu/iemocap/Busso_2008_iemocap.pdf) · [Train 几何复核](visual/iemocap_train_geometry_evidence.json) · [匹配实现](visual/extract_visual.py#L217)

Train 和 Validation 的 5,810 行侧写均记录了匹配角色和时间窗。全部行的 Canonical 说话人、话语 ID 后缀、对话 ID 标记角色、回执目标栏位相符，中缝均达到冻结阈值。每个有效视觉行选中帧索引均位于固定的 8 Hz 话语时间窗，且与回执中排名第一的目标栏轨迹帧数一致。若同栏有多条稳定轨迹，首选轨迹的中位人脸框面积须达到次选的 1.8 倍。Train 有 374 条多候选话语，仅 2 条满足该条件。Validation 有 71 条，均保留歧义缺失。 [检测和提取实现](visual/extract_visual.py#L295)

| 集合 | 左栏（标记佩戴者）有效 / 目标话语 | 右栏（另一位）有效 / 目标话语 |
| --- | ---: | ---: |
| Train | 2,454 / 2,650（92.60%） | 2,115 / 2,513（84.16%） |
| Validation | 305 / 332（91.87%） | 229 / 315（72.70%） |

覆盖存在栏位差异。中缝和 ID 可验证输入几何与目标栏位，旁证中的轨迹长度可验证匹配算法输出。24 帧人工复核用于确认栏位约定，逐话语轨迹身份仍缺独立人工真值。

## MELD 多人镜头

MELD 使用原始话语级 MP4，音画同步从同一 MP4 的音轨计算。Canonical speaker ID 记录在回执中，候选人脸靠稳定轨迹、嘴部活动与声音能量变化选择。单一合格轨迹仅在嘴部活动达到阈值时通过。多条合格轨迹使用扣除时移惩罚的音画相关，最高值至少 0.22。如果有至少两个候选具备有效相关且嘴部活动达标，第一、第二名差至少 0.12。本次使用逐话语回执重新核对这些阈值、候选数、选中帧范围和视觉输出掩码。 [匹配实现](visual/extract_visual.py#L166)

| 轨迹证据 | Train | Validation |
| --- | ---: | ---: |
| 获得两条或更多检测跟踪轨迹 | 8,109 | 879 |
| 进入多候选同步分支 | 4,987 | 535 |
| 多候选经音画同步通过 | 2,571 | 266 |
| 多候选因同步不足拒绝 | 1,681 | 187 |
| 多候选因候选分差不足拒绝 | 735 | 82 |
| 单一合格轨迹经嘴部活动通过 | 4,374 | 495 |
| 单一合格轨迹因嘴部活动不足拒绝 | 121 | 15 |

音画同步通过的首选分数中位数为 Train 0.461、Validation 0.450。在实际比较两个有效分数的通过样本中，Train 1,964 条、Validation 201 条的第一、第二名分差中位数分别为 0.306 和 0.338。检测跟踪轨迹条数会受镜头切换和轨迹断裂影响，可能包含同一演员的分段轨迹。Canonical speaker 字段提供话语角色，自动匹配的正确率需要单独的人脸到角色标注。有效率和相关系数只衡量当前提取流程的接受情况。

## 官方模型的零输入行为

- M³Net 与 CMERC 的发布加载器直接将原始数组转为 float32。每条真实话语的 `umask` 为 1，批处理时用 0 填充序列尾部。已发布的零向量也随其真实话语进入模型。此前对官方缓存按 Canonical Train/Validation 核对，IEMOCAP 有 19/2 条全零视觉行，MELD 有 3,407/95 条。缓存没有逐行缺失原因，其零值来源无法由数组确定。 [M³Net 加载器](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/dataloader.py#L23-L83) · [CMERC 加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L38-L113) · [发布特征审计](../audits/cmerc_feature_extractor_20261129/VISUAL_EXTRACTOR_AUDIT.md)
- 两个官方代码库的多模态图模型以 `qmask` 表示说话人，以 `umask` 推导真实序列长度。其前向接口没有逐话语模态有效掩码。音频、视觉先过带偏置的线性层，再随有效话语范围构图。全零输入可在第一层变成偏置向量，并参与后续上下文传播。 [M³Net 训练入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L172-L207) · [M³Net 前向](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model.py#L772-L833) · [CMERC 前向](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L772-L833)
- 官方 CMERC 辅助视图在启用 `contrastlearning` 或 `calibrate` 时，对批内各对话已补齐的模态张量沿时间维求平均，再将均值沿时间维重复展开，用作额外前向的替换输入。LYX 的天然缺失来自数据或提取回执，缺失占位与该辅助视图的均值替换具有独立语义。 [CMERC 辅助视图](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L231-L250)

## LYX 数据适配与监督

LYX baseline 的输入约定是保留每条 Canonical 话语，并仅对无效模态使用已校验的零占位。真实话语继续参与模型上下文。 `feature_store.load_dialogues()` 保留每模态的 `valid`、`missing_reason`、话语时间和 Canonical ID。 `training_batch.collate_reconstructed()` 输出时间优先的特征与 `qmask`、批次优先的结构 `umask`。逐模态 `modality_valid` 与不补齐的原因列表由适配器另行保留，官方模型接口没有接收这两个元数据。补齐位置和真实话语中的缺失模态可以通过 `umask` 区分。 [数据加载器](feature_store.py#L42) · [批组装](training_batch.py#L10) · [接口规格](FEATURE_INTERFACE_SPEC.json)

IEMOCAP Train 有 51 条、Validation 有 1 条未知情绪标签话语。清单将其标为 `null`，加载器转为 `-1`。这些行保留在序列和图中，适配器仅在监督侧通过 `supervised_rows` 将其排除，`known_targets` 只包含已知标签。Test 不产生这两个监督字段。后续训练入口须显式使用该适配器和监督掩码，使所有依赖标签的损失项范围一致。本轮的审计及适配器不改变官方训练入口。 [标签加载](feature_store.py#L101) · [监督行选择](training_batch.py#L43)

零占位是可追溯的输入政策。覆盖率由模态、数据集、镜头和匹配分支共同决定。当前证据支持接口与规则一致性，未测量缺失模态下的模型性能、说话人匹配准确率或新旧提取空间的等效性。

## 证据摘要

| 文件 | SHA-256 |
| --- | --- |
| 正式 `feature_manifest.json` | `d9f1ce4aea30bfb52a2f6e098763c38bd8f6cc80388bed00c9f88da25c56ca96` |
| `raw_input_manifest.jsonl` | `b5d71e7652d71b16726a2889315271cc3873dba4b768609a00b60f064ae1f12a` |
| Canonical Split manifest | `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2` |
| 视觉配置 | `868c62086851336a2ced807fc308e1687d35bc75489e9a5a090281ce40c21744` |
| IEMOCAP 视觉 Train `train.rows.jsonl` | `760668c54b025e65a9e5bdeb65b6fc3cb2843efc735c5966a042691c4715bc2c` |
| IEMOCAP 视觉 Validation `validation.rows.jsonl` | `a939dca62b1a4e49f129810aff83bddf9d310b7e93c76293dcc11e11ca8e4ee9` |
| MELD 视觉 Train `train.rows.jsonl` | `404fca0e3f3260fe48213f60841cc9fe0bd30725c9f34690eb8495684a9bd1d6` |
| MELD 视觉 Validation `validation.rows.jsonl` | `5a42e894efcc80437ed851c7abdbef01d666f5508a0ce0099793a728f7386300` |
