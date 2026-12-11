# 特征输入审计：IEMOCAP D 与 MELD MinMax B + Visual V0

**结论：两库当前冻结组送入模型的文本、音频和视觉数值确为 LYX 重建结果；20 个生效配置绑定同一数据集内完全相同的输入。发现 IEMOCAP 51 条原始未知标签在 Train 被当成类别0监督，正式重训前必须修复监督策略。另有历史源顺序的时间倒序和官方共同掩码抑制技术有效重建观察，不能把这些事实与特征数值来源混为一谈。**

本报告只读取 Canonical Train/Validation 的重建分片、签名元数据和生效配置。未读取 Test 标签、Test 分片或 Test 预测；模型前向和优化器更新均为0。未加载官方特征值作为模型输入，也未反序列化混合缓存的 `audio`、`visual`、`official_text` 数值成员。所有源码行号对应原运行工作区 `/data2/yb/paper/lyx-msa/CMERC`，完整文件哈希见 [FEATURE_EVIDENCE.json](FEATURE_EVIDENCE.json) 的 `sources`。

## 1. 固定输入与版本身份

| 数据集 | 运行组与路径 | 文本 | 音频 | 视觉 |
|---|---|---|---|---|
| IEMOCAP | `features_reconstructed_v2/av_rebuild_20261204/formal`，运行 arm=`D` | LYX COSMIC 四层BOS，4×1024 | LYX IS10，1582维，Train-only z-score | LYX DenseFace原生342维，历史V0 |
| MELD | `features_reconstructed_v2/meld_scaler_ablation_20261204/arm_B`，内部运行 arm=`D` | 同一冻结COSMIC提取协议，4×1024 | MinMax B配套BiGRU的300维输出 | `full_generation/MELD/visual`历史V0，342维 |

“MinMax B”的B是音频缩放对照组名称；其内部仍调用双路重建的运行arm D。`audio_visual_reconstruction/downstream_data.py:14`定义D选择rebuilt音频和视觉，`:20`锁定输入宽度；`prepare:197`固定调用文本B（`lyx_text`），`:209`选取D的重建值，`:211`再应用共同有效掩码。历史视觉生成目录/代码有V2命名；本轮V0身份由固定分片路径及哈希确认，未引用Visual V3或Combined数组。

### 20个配置的输入一致性

已逐一读取2数据集×2模型×5Seed的实际`effective.json`并核验登记哈希，全部为D、`arm_variant={audio:rebuilt,visual:rebuilt}`。数据加载函数不接收model参数；M³Net与CMERC复用同一份重建tensor、样本键、标签和缺失掩码，差异在模型/损失/训练顺序，不在数值特征来源。20个路径和哈希全部列于JSON的`effective_run_feature_bindings`。

| 数据集 | 共同数据绑定SHA-256 | 配置数量 | 宽度检查 |
|---|---|---:|---|
| IEMOCAP | `b5f49be6758633557259d9c225409d7976aa660d4c162df715fe18f67db189eb` | 10 | `{'text': [4, 1024], 'audio': 1582, 'visual': 342}` |
| MELD | `ad27353028464c777350716f0b78179fa2bb4aae4b6b8b75690896bb498935e3` | 10 | `{'text': [4, 1024], 'audio': 300, 'visual': 342}` |

### 真实Train/Validation分片及SHA-256

以下均为当前文件字节重新计算的哈希，与冻结manifest一致。文本独立原始分片经键重排后，与实际aligned缓存中的LYX文本逐位相等；缓存中的官方文本成员未解码。

| 数据集/划分 | 模态/维度 | 实际文件路径 | SHA-256 |
|---|---|---|---|
| IEMOCAP/train | text `5163×4×1024` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/hybrid_text_20261204/text/IEMOCAP/train.npz` | `b605751024d0e0246f3f7006681bc4c9500e38a9f905bd6e7a1d268278a76e5e` |
| IEMOCAP/train | audio `5163×1582` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/av_rebuild_20261204/iemocap_audio/normalization/zscore/train.npz` | `32359f76a36726945b5c2dd3324d2e9413a5605e9657f6cc38d0b31923e24c1d` |
| IEMOCAP/train | visual `5163×342` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/train.npz` | `08b300f068492215c9cd99dd2d002f2be19cb0046d766a0c289e299651d2cdf1` |
| IEMOCAP/validation | text `647×4×1024` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/hybrid_text_20261204/text/IEMOCAP/validation.npz` | `31578a9d2f61f1a5b3214ebde9c9c2580f82f4f8ec78a2f0940705d317730225` |
| IEMOCAP/validation | audio `647×1582` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/av_rebuild_20261204/iemocap_audio/normalization/zscore/validation.npz` | `d3040c1412d147e53e374c8e5e62717cfa0cddf706a61250deda516f79ecd249` |
| IEMOCAP/validation | visual `647×342` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/validation.npz` | `76cc794f5ceb8cfa715120a69669af48a06839099bd0dd31505809d86562e5f4` |
| MELD/train | text `9989×4×1024` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/hybrid_text_20261204/text/MELD/train.npz` | `dc9c4e40509a65a028387a9b8f966e9d58cf81e18c9e4195c6ac8a30c450b5e4` |
| MELD/train | audio `9989×300` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/meld_scaler_ablation_20261204/minmax/train.npz` | `2234a6f601970ab4a9b458fd728fee5e3c8366bd473c41c1ef901d9bd76c68b2` |
| MELD/train | visual `9989×342` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/full_generation/MELD/visual/train.npz` | `720e62498c7b8b7608f4d3afc447ba93922c894157d7c3b337b0e34b2537d28d` |
| MELD/validation | text `1109×4×1024` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/hybrid_text_20261204/text/MELD/validation.npz` | `16762cca2680f797073683289bd156bca04dac50437605c0d9a547f8fbccac8e` |
| MELD/validation | audio `1109×300` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/meld_scaler_ablation_20261204/minmax/validation.npz` | `95ecee29fb95dc9c2f96c5bdf3051e04cf4b7cab003019db3759f971766dd8cf` |
| MELD/validation | visual `1109×342` | `/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/full_generation/MELD/visual/validation.npz` | `00e3eb366c03a84d268cdf7ebba8f1f8d88cc8ce45fd7447704abab660de03f5` |

四个旧对齐容器的路径/哈希亦在JSON中保留。容器仍含未使用的官方A/V/Text成员，因此不能仅凭容器名称或文件存在就认定模型使用官方特征。模型输入来源要以选中的成员、重建替换和最终tensor为准。

## 2. 官方数值是否泄入模型输入：运行期独立性检查

历史`downstream_data._merge:147`会从aligned参考容器读取官方A/V数值及valid掩码，随后D在`prepare:209–215`用重建值完整替换。为遵守本轮限制，审计脚本没有走这些官方数组成员的解码：临时覆盖`hybrid.load_arrays`，仅允许ID、speaker、时间、Train/Val标签、LYX文本、valid元数据，并以全0或全37的合成占位替代原官方A/V数组。没有修改磁盘上的源码或文件。

随后实际调用未修改的`downstream_data.prepare(role,"D",dataset,...)`。在全部4个Train/Val角色上，0/37两次输出逐位一致，且音频/视觉逐位等于独立重建分片经过相同键重排和有效性掩码后的值；文本逐位等于独立COSMIC分片。这项检查不调用模型、不加载checkpoint、不使用官方特征作为输入。

这证明当前D路径对官方**数值**没有残留依赖，但官方**有效性元数据**仍参与共同掩码。若下一阶段要求连官方数值容器也不准读取，需把读取器改成重建专用入口并保留相同签名键/标签/历史mask；当前Phase1未实施该修改。

## 3. ID、标签、speaker、时间和Padding

每个分片以Dialogue ID、Utterance ID及源索引连接；无重复键、漏键或多对一连接。全部已知标签、speaker索引及起止时间都与Train/Validation-only签名清单逐项一致；speaker检查为每条真实话语恰有一个激活slot。Train/Val对话集合不重叠。

| 数据集/划分 | Dialogue | 全部话语 | 原始已知标签 | 原始未知标签 | 实际batch监督 | 未知但被监督 |
|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP/train | 108 | 5163 | 5112 | 51 | 5163 | 51 |
| IEMOCAP/validation | 12 | 647 | 646 | 1 | 646 | 0 |
| MELD/train | 1038 | 9989 | 9989 | 0 | 9989 | 0 |
| MELD/validation | 114 | 1109 | 1109 | 0 | 1109 | 0 |

### F-IN-01：已证实，IEMOCAP训练未知标签被错误监督（重训前必修）

`hybrid_feature_reproduction/data.py:362`只有Validation且selection=True才使用`masked_labels`，Train使用`cache_labels`。原始未知标签在旧cache中编码为0（`:241–243`分别保留cache与raw masked两列），`:395–396`据`cache_labels>=0`建立监督mask。`audio_visual_reconstruction/downstream.py:93–96`训练调用未改写这项策略；`hybrid_feature_reproduction/train.py:188–189`也仅在Validation开启selection。

实际原始Train有51条`masked_labels=-1`，同一位置全部`cache_labels=0`。审计遍历实际data.prepare输出并调用实际`collate_dialogues`，`umask & label_mask`确实把这51条都纳入可监督集合，最终Train监督5163而不是5112；Validation的1条未知正确排除。训练损失消费该mask的更多证据见TRAINING_PROTOCOL_AUDIT.md。

这是已证实的监督口径问题，不是特征键错配。应在下一阶段对M³Net、CMERC及其Difficulty/辅助损失统一采用原始已知性mask，保留未知话语作为无标签上下文；不应删除其位置或把它们补成类0。本轮未修复历史代码，也未改写旧结果。无法仅凭该问题断言其解释全部F1/ECE差异。

### F-IN-02：已证实的历史源顺序与时间不单调；性能影响待验证

| 数据集/划分 | 相邻真实onset下降次数 | 涉及Dialogue数 | 与Canonical位置不同的话语数 |
|---|---:|---:|---:|
| IEMOCAP/train | 84 | 46 | 176 |
| IEMOCAP/validation | 13 | 5 | 28 |
| MELD/train | 23 | 23 | 87 |
| MELD/validation | 4 | 4 | 8 |

这里检查的是同一Dialogue内`timestamps[:,0]`的实际下降，不是仅比较两个索引。全部timestamps逐项等于签名清单的`utterance_start_seconds/utterance_end_seconds`；均有限，未发现结束早于开始。历史实现显式沿用发布缓存源顺序（`hybrid.data.prepare:375–379`），并在构建清单中统计`nonmonotonic_source_time_steps`（`:254`）。因此身份/标签对齐成立，与真实时间严格递增是两个不同命题。

两模型使用同一顺序。数据集原标记时间本身可能存在重叠或误差，本轮不借助原媒体人工核验它们的时间真值；也没有通过性能实验评估重排的收益。下阶段须先写明“历史源顺序”还是“按真实时间稳定排序”的协议，按键同步重排全部特征/标签/speaker后才可建立新的顺序变体，不能静默改变本轮冻结历史基线。

### Padding与缺失的张量契约

`downstream_v2/data.py:103–117`使用0填充特征与speaker、-1填充标签，并独立构造umask、label_mask、modality_valid。审计使用每批2个Dialogue遍历全部Train/Val，只验证数据装配契约：所有Padding特征/speaker为0、模态有效mask为false、标签为-1；全部通过。真实缺失行也均为精确0，valid=true的重建向量没有全0行，所有重建值有限。

这一结果不等价于前向传播对Padding不敏感。BatchNorm和双向GRU是否还使用Padding，以及真实历史batch_size，分别由SOURCE_CODE_AUDIT.md、TRAINING_PROTOCOL_AUDIT.md核查。

## 4. 缺失模态与官方共同掩码

`downstream_data.py:161`使用`official_valid & rebuilt_valid`，`:211`写0占位，同时保留独立bool mask。当前掩码是旧四组公平比较留下的固定协议，不是本轮新增规则。下表“重建有效”仅指冻结技术valid标记，本轮未通过人工媒体审核评定其目标说话人匹配准确率。

| 数据集/划分 | 模态 | 原重建有效 | 官方mask有效 | 模型实际有效 | 技术有效重建被官方mask屏蔽 | 最终零占位 |
|---|---|---:|---:|---:|---:|---:|
| IEMOCAP/train | audio | 5163 | 5163 | 5163 | 0 | 0 |
| IEMOCAP/train | visual | 4887 | 5144 | 4878 | 9 | 285 |
| IEMOCAP/validation | audio | 647 | 647 | 647 | 0 | 0 |
| IEMOCAP/validation | visual | 602 | 645 | 600 | 2 | 47 |
| MELD/train | audio | 9988 | 9988 | 9987 | 1 | 2 |
| MELD/train | visual | 4012 | 6582 | 2786 | 1226 | 7203 |
| MELD/validation | audio | 1108 | 1109 | 1108 | 0 | 1 |
| MELD/validation | visual | 445 | 1014 | 421 | 24 | 688 |

MELD Train视觉原重建4012/9989，但模型实际仅观察2786/9989（27.89%）；1226条已有非零重建向量被历史共同掩码排除。Validation为445→421（37.96%）。这可能限制视觉贡献，属于需要受控验证的机制假设；不能据此解释两模型接近、宣称目标脸正确或直接取消掩码。为保持本任务指定基线，应保留历史掩码作为对照；若以后研究独立重建mask，应单独冻结新版本，保持V0向量和值不变，不能悄悄混入V3或按Test收益选择。

## 5. 归一化、分布异常与泄漏检查

### IEMOCAP：Train-only z-score已独立逐位重放

实际参数文件：`features_reconstructed_v2/av_rebuild_20261204/iemocap_audio/normalization/IS10_TRAIN_NORMALIZATION.npz`，SHA-256=`53ae09a9bb6db01ca7e705eb364449b3fa619358050dbb29eadde17974c32028`。从5163条LYX原始IS10 Train向量重新计算mean/std，与保存参数逐位一致；将相同参数应用Train和Validation，输出与当前两个z-score分片逐位一致、最大误差0。

源文件`audio_visual_reconstruction/iemocap_audio.py:174–183`在同一容器还保存用于历史诊断的官方仿射slope/offset；当前选定`zscore`仅在`:194`使用LYX Train的mean/std。审计没有读取或使用这些官方仿射数组，也没有使用官方特征计算本轮输入。Validation未参与mean/std拟合。

IEMOCAP音频Train有效值范围[-40.369370,56.841011]，Validation[-30.054625,144.408508]，全部有限。z-score不保证范围[-1,1]或[-3,3]；大值属于可量化的分布/离群风险，不是已证实的数值错误或数据泄漏。若要研究鲁棒缩放或裁剪，必须作为后续Train/Val独立变体，不能修改当前已冻结分片。

### MELD：MinMax由Train极值拟合，未对Validation重拟合或裁剪

实际scaler文件：`features_reconstructed_v2/meld_scaler_ablation_20261204/minmax/scaler.npz`，SHA-256=`4afa7534387277b5505005ef06d3050e5ec260befbf8c10e62f5a5c2a9de7ae5`。独立读取9988条有效LYX原始ComParE Train向量的固定1611列，重算极值与保存low/high逐位相等；scale与max-min逐位一致。源码`meld_scaler_ablation/candidate.py:70–91`只在Train拟合，Validation只作诊断。

按冻结参数重放，Train缩放范围[0,1]；Validation范围[-0.509297,5.881423]，79个元素<0、185个>1，涉及11.10%的有效话语，与原签名收据逐项一致。这是未裁剪Train-only MinMax在留出数据上的合法越界，不能为了使Validation落在[0,1]而重新拟合或裁剪。

注意这些范围指BiGRU之前的1611维输入。实际M³Net/CMERC接收BiGRU输出300维，Train范围约[-0.999997,0.999997]、Validation约[-0.999982,0.999977]；与tanh输出相符。MELD BiGRU固定33步、真实音频/填充独立Masking(0)见`meld_audio_official_recovery/minimal.py:78–98`；当前Phase1没有重新前向或训练该编码器。

### 文本和外部预训练来源边界

COSMIC冻结清单`unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json`记录两库各30轮，按Validation Accuracy选择；IEMOCAP监督Train5112/Val646，MELD9989/1109。`prepare_inputs.py:115–138`明确仅写出已知Train/Val标签，IEMOCAP未知51/1均排除，和下游误监督问题不同。当前特征训练/导出已冻结，未在本轮重新拟合；本轮核验的是当前特征分片和已有训练来源链，不声称重新核验远程5GB文本checkpoint字节。

视觉使用既有LYX FER+训练的DenseFace编码器；当前数据审计没有重新训练或复制权重，也没有从向量统计推断人工目标脸匹配准确率。外部预训练语料的全面重叠排查不在当前已验证范围。

### Train/Validation交叉重复

| 数据集 | Dialogue交集 | 原音频文件SHA交集 | 原视频SHA交集 | 完全相同音频向量种数 | 完全相同视觉向量种数 | 原文本SHA交集 | 相同文本向量种数 |
|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 0 | 0 | 0 | 0 | 0 | 88 | 47 |
| MELD | 0 | 0 | 0 | 0 | 0 | 73 | 43 |

比较排除了无效全零音视频占位。短语/文本内容重复及相同确定性文本编码本身不证明划分泄漏。本轮未发现Train/Val对话重叠、相同原媒体哈希跨划分或音视觉完全相同有效向量跨划分。这个结论只覆盖上述精确检测，不等于证明不存在所有近似重复或更广泛的预训练语料重叠。

## 6. 优先级与下一阶段固定项

| 分类 | 结论与建议 |
|---|---|
| **必须修复** | IEMOCAP51条原始未知标签不应作为类0参与分类、CC、对比监督及Difficulty目标；两模型统一修正原始已知性mask，保留上下文位置。 |
| **必须明确并冻结** | 历史源顺序与时间序列不等价；重训前说明选用的顺序，任何新重排单列为协议变体。若严格要求读取过程也完全不接触官方向量容器，改造为重建专用读取器并验证输出等价。 |
| **需要实验验证** | 官方共同mask抑制重建观察的影响、IS10留出离群值的影响、时间重排的性能影响；本阶段不运行这些消融。 |
| **应保持不变** | 指定D/MinMax B+Visual V0的重建分片、Train-only变换、COSMIC四层BOS、输入维度、Canonical Train/Val划分、样本键与speaker映射、原五Seed；不得使用Test重选特征或处理参数。 |

## 7. 可复算与证据

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
  experiments/baseline_retraining_20261211/phase1_audit/audit_features.py \
  --root /data2/yb/paper/lyx-msa/CMERC \
  --output /tmp/FEATURE_EVIDENCE.recheck.json
```

脚本对所有签名Train/Val文件逐个验证SHA-256；原始TV监督清单必须逐行属于train/validation，NPZ读取路径只允许这两种角色；混合对齐容器仅按成员白名单访问。只输出聚合统计、配置/文件路径和哈希，不输出逐话语标签、文本、Token、特征或样本ID。运行期shadow只影响该独立进程内的加载函数，退出时还原；磁盘原代码、历史文件与权重无变更。
