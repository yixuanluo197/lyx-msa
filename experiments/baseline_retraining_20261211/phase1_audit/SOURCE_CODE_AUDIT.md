# M³Net / CMERC 源码审计（Phase 1）

状态：`AUDIT_ONLY_NO_FORMAL_TRAINING`。只读对照官方源码与实际 LYX 训练路径；额外验证仅使用人工构造的 CPU 张量和随机初始化模型。未打开任何数据集数组、模型权重文件、Test 标签或 Test 预测数组；未执行优化器更新、训练、学习率搜索或 Test 前向。源代码未修改。

## 1. 版本与证据范围

- 官方 M³Net：[M3NET @ 4d0fa88cd4f92c72b053527e877763f54e29ccb2](https://github.com/feiyuchen7/M3NET/tree/4d0fa88cd4f92c72b053527e877763f54e29ccb2)；本地只读镜像 `/data2/yb/paper/lyx-msa/M3NET-reference/`，HEAD 精确匹配，工作区干净。
- 官方 CMERC：[CMERC @ 815c7c060914f5b55db816c0ba3662b11d08552f](https://github.com/HITSZ-HLT/CMERC/tree/815c7c060914f5b55db816c0ba3662b11d08552f)，通过本地 Git 对象 `git show <commit>:<path>` 逐文件取证，没有检出或执行官方训练入口。
- LYX 实际源码根目录 `/data2/yb/paper/lyx-msa/CMERC/`，HEAD `05c1789`；本轮 GitHub 审计分支基于最新 `origin/main=2d7477e795e1adfeb3d0c7261fcdf007c286b109`。分支基点与历史运行代码版本是不同概念，不能把 origin/main 默认文件当成冻结模型的实际配置。
- 当前工作区历史修改集中在 `formal_modality_interference/` 与文本干扰资产，审计不改动它们。实际训练代码的归属与每个 Seed 的运行 `effective.json/code_sha256` 绑定，见 `TRAINING_PROTOCOL_AUDIT.md`；本报告列出当前所审文件完整哈希。
- 证据：`SOURCE_EVIDENCE.json`、可复核 CPU 脚本 `source_probes.py`、实际输出 `SOURCE_PROBES.json`。所有证据为聚合统计，没有逐话语标签或特征。

历史签名的边界：20份`effective.json`各记录25个文件，500次匹配仅覆盖这份登记清单。实际导入的`official_iemocap_reproduction/train.py`分批helper和`meld_scaler_ablation/downstream.py`入口均未登记，也没有完整run Git commit/diff快照。本文为这些遗漏文件提供当前检查与哈希，不能把它们冒称已与历史运行逐字节绑定。后续须补齐完整依赖冻结；本缺口本身不证明旧分数计算错误。

### 1.1 官方原始实现与LYX修改的逐文件归属

| 文件/路径 | 对照结果与LYX修改 | 当前冻结模型是否实际执行 |
|---|---|---|
| `model.py`、`model_GCN.py`、`high_fre_conv.py` | 与官方M³Net固定版本逐字节相同；model.py同样与官方CMERC对应基础实现一致 | 构造层及高频门控参数被使用，legacy `Model.forward` 被适配器显式前向替代 |
| `model_cm.py` | 相比CMERC815，新增causal条件、对应单向GRU/Transformer/LayerNorm与参数校验；FocalLoss onehot改成输入同设备创建 | 选定`causal=False`，causal分支不执行；模型模块布局与M³Net同形 |
| `model_hyper.py` | 增加独立causal图分支；非因果原结构保留 | 当前模块构造保留原slot参数，实际图运算走`cmerc_graph.py`的mask-aware设备原生重写 |
| `HypergraphConv.py:150` | 官方反向流propagate传`size=(num_edges,num_nodes)`；LYX改为与原edge_index轴一致的`(num_nodes,num_edges)`，修复PyG逆向形状约定 | 选定低频运算由`cmerc_graph._low_operator`显式执行，未直接调用legacy propagate |
| `clloss.py` | 将多处无条件`.cuda()`换成`.to(features.device)` | 选定训练使用cmerc_adapter里的CKSCL等价表达式与singleton保护，而不是调用该旧类 |
| `downstream_v2/*adapter.py`、`cmerc_graph.py` | LYX新增加缺失观察、设备原生图、独立监督mask与严格输入形状检查 | 是；本文以最终MatchedAvailabilityAdapter覆盖后的路径为准 |
| `audio_visual_reconstruction/downstream_data.py`、`hybrid_feature_reproduction/data.py` | LYX特征按Canonical键对齐，文本选择lyx_text，AV依据D组替换；官方有效性只作为历史共同掩码参照 | 实际最终输入见FEATURE_INPUT_AUDIT，审计探针未加载任何官方特征 |
| `hybrid_feature_reproduction/train.py` | LYX完整训练/恢复/Validation选模与来源绑定，替代发布脚本逐epoch查看Test的策略 | 是；本阶段只读取代码与档案、不调用fit |

其中“参数同形”不代表全部前向与发布零占位行为完全相同；LYX明确改变了缺失模态入图资格和部分移除均值。本报告把这些修改单列，不将其隐藏在“官方原样复现”表述中。

## 2. 真正的调用链，避免审错入口

两库当前冻结模型都复用以下路径：

`audio_visual_reconstruction.downstream.inherited_trainer` → `hybrid_feature_reproduction.train.fit` → `MatchedAvailabilityAdapter.forward_batch` → `downstream_v2.cmerc_graph.graph_forward` → 分类头。

- IEMOCAP D 的定义是重建音频、重建视觉，文本固定 LYX COSMIC；`audio_visual_reconstruction/downstream_data.py:14` 的 ARMS 中 D 两路均为 `rebuilt`。
- MELD MinMax B 是音频 scaler 实验命名；其实际 AV arm 同样为 D。`meld_scaler_ablation/downstream.py:21` 将 `minmax_b` 映射到 D，`:32` 绑定对应 `arm_B` 实验目录。不要把这里的 B 当成 AV 四组实验的 B（后者仍使用官方视觉）。
- `audio_visual_reconstruction/downstream.py:36` 的适配器同时用于 M³Net、CMERC；`:105` 的上下文管理器只替换训练器的输入、配置、模型工厂和来源哈希绑定，训练循环复用原函数。
- `hybrid_feature_reproduction/train.py:37` 强制 `visual=342`，覆盖早期 `downstream_v2/protocol.json` 中 IEMOCAP 的 100 维默认值。当前 D 输入是 342 维，不能依据旧 V2 文档或构造器默认值写成 C100。
- 根目录 `train.py/train_cm.py/dataloader.py` 保留历史官方及 LYX 其它分支逻辑；它们并不是这 20 个冻结运行的训练入口。尤其根 `train_cm.py` 的新增 causal/诊断分支不能直接当作本次基线已启用的逻辑。

## 3. 结构、前向、Mask、GRU、BN、Dropout

| 项目 | IEMOCAP D | MELD MinMax B + V0 | 来源 |
|---|---|---|---|
| 文本输入 | 4×1024，四层分别 BN 后等权均值 | 同左 | `audio_visual_reconstruction/downstream.py:44` |
| 音频/视觉输入 | 1582 / 342 | 300 / 342 | `downstream_v2/m3net_adapter.py:21`；实际 visual 覆盖在 hybrid/train.py:37 |
| 模态投影宽度 Dg | 512 | 1024 | `downstream_v2/cmerc_adapter.py:23`；m3net_adapter.py:127 |
| 文本线性层 | 1024→512 | 跳过已定义的 linear_l | `audio_visual_reconstruction/downstream.py:48`；官方 M3 model.py:791 |
| 文本循环层 | 2 层双向 GRU，每向256 | 2 层双向 GRU，每向512 | `model.py:632`；model_cm.py:658 |
| GRU 层间 / 分类前 Dropout | 0.5 / 0.5 | 0.4 / 0.4 | 相同 dropout 参数；`model.py:632,687` |
| 音频/视觉循环层 | 不启用，线性投影直接入图 | 同左 | `av_using_lstm=False`，cmerc_adapter.py:26 |
| 图模块 | HyperGCN，direct，3 低频层、4 高频层 | 3 低频层、3 高频层 | 两模型工厂与 protocol dataset 配置 |
| 图隐藏宽度 / 分类头输入 | 512 / 3072 | 512 / 3072 | `model.py:661,698`；随机模型实测 |
| Speaker / Modal embedding | 启用 / 不启用 | 启用 / 不启用 | 两模型工厂 |
| 缺失模态 | 独立 modality_valid，保留话语坐标、零占位，排除无效图节点与边 | 同左 | `downstream_v2/m3net_adapter.py:27`；cmerc_graph.py:112 |
| Padding / 监督 | `umask` 表示真实前缀，`label_mask` 单独控制监督 | 同左 | m3net_adapter.py:74；run.py:119 |

随机初始化 CPU 构造验证：同一 Seed、同一数据集的 M³Net 与 CMERC **state_dict 的键、形状、初值逐位相同**，最大差为 0。参数量分别为 IEMOCAP 6,553,160、MELD 14,109,769。这证明两者复用同一 backbone 的设计，不能据此推断历史训练 checkpoint 被误复用。CMERC 的差异主要在辅助目标和课程学习，不是换一套更大的推理网络。

### 3.1 LYX 修改中已证实正确的部分

- 音/视觉投影只作用于真实观察，避免缺失零向量经过线性层偏置变成伪观察；`m3net_adapter._selected_transform` `:27`，实际调用 `audio_visual_reconstruction/downstream.py:51`。
- `cmerc_graph.graph_forward` `:120` 在共享 fc1 前后清除缺失节点；低频 incidence 与高频边都按观察 mask 排除，重新计算归一化，末层再清零无效块。
- 高频门控的设备原生分块重写使用 `tanh(W_target*x_target + W_source*x_source + b)`，与原 `high_fre_conv.py:33` 的拼接线性门控相同；时序边、跨模态边和原可学习 slot 的索引语义保留。低频默认 attention=False，保留原始两次传播与 LeakyReLU，见 `cmerc_graph.py:32`。
- 实际随机模型夹具把无效视觉的载荷改成 NaN，输出仍全有限、对应输入梯度精确为 0。此项为当前代码实测，不是仅引用旧报告。
- 旧 `downstream_v2/M3NET_MASK_IMPLEMENTATION.md` 描述 masked/packed 文本路径；**当前 D/MinMax 冻结模型覆盖成 released-text 的 BN/GRU 路径**。两份说明讨论的是不同 forward 条件，正式重训必须明确选哪条。

### 3.2 已证实的继承行为：文本 Padding 会影响真实话语输出（SRC-02）

`MatchedAvailabilityAdapter.forward_batch` `audio_visual_reconstruction/downstream.py:44–50` 把全矩形 B×T（包括 Padding）送入四路 BatchNorm，然后直接调用未 pack 的双向 GRU。`model.py:730`、官方 CMERC `model_cm.py:730` 同样如此，属于主动保留的发布兼容行为。

本轮同一随机初始化 IEMOCAP 网络、同 3 条全模态有效的合成话语，唯一变化是把时间轴由3补零到7：

- eval 模式真实三行 logits 最大变化 **0.003272973**；此时 BN 固定，因此能直接验证未 pack 的反向 GRU 受尾部 Padding 影响。
- 单独隔离当前文本 BN 的 train 模式，真实行输出最大变化 **2.414309**，running_mean 最大变化 **0.117055**。

这说明改变批大小、同批最长对话或分批方式，会改变真实输出/训练轨迹；不是把 loss 上的 padding mask 做好就能消除。历史重放应保留原分批；未来改 masked BN/packed GRU 应作为双方共享的新实现条件进行 Train/Validation 验证，不能静默更新后宣称只是重跑旧基线。

### 3.3 原实现中的未用参数与容量约束

`HypergraphConv.py:119` 的矩阵乘权重语句被注释；默认 attention=False 时，部分 hyperconv weight、edgefc/hyperedge_attr 不参与输出。MELD `linear_l` 以及 concat_DHT 下另一分支的 hidfc 也不参与实际预测。这些参数缺少梯度是已发布路径的结构特征，不能把“有参数 grad=None”一概当成训练失败。

`cmerc_graph.py:35` 保留原可学习 edge slot 上限；`official_iemocap_reproduction/train.py:75` 在固定16 Dialogue分批下预先检查 `max_utterances=952`，超限会报错，而不是静默拆批。这是可复现性保护；未来改变batch需要重新验收。

## 4. 损失：名称、启用和梯度证据

### 4.1 实际总目标

`downstream_v2/run.py:119`：无 teacher 的 M³Net 使用分类损失；CMERC 有 teacher 时调用适配器 `training_loss`。

`downstream_v2/cmerc_adapter.py:174–193`：

`L = L_classification + rank_weight×Σ五视图hinge(logp_removed[y]−logp_clean[y]) + mscl_weight×Σ三模态CKSCL + cscl_weight×Σ两上下文CKSCL`。

| 数据集 | CC/rank | MSCL/modal | CSCL/context | 课程增长 |
|---|---:|---:|---:|---:|
| IEMOCAP | 0.005 | 0.05 | 0.05 | 0.15/epoch，Epoch7起全量 |
| MELD | 0.002 | 0.15 | 0.15 | 0.4/epoch，Epoch3起全量 |

启用由实际 CMERC model/teacher 路径和 `v2_coefficients` 确定；不能因为本次有效配置不含根 `train_cm.py` 的 `--calibrate` 文本旗标就判定 CC 没开。逐 Seed 生效值与完整训练预算以 `TRAINING_PROTOCOL_AUDIT.md` 的档案检查为准。

- **CC**：五路“去文本、去音频、去视觉、去同说话人上下文、去异说话人上下文”的真类 log-probability hinge。源代码不是完整输入扰动强度实验，也不是 E2 的 D_pred/μ。
- **MSCL / CSCL**：依据 Clean 与对应移除视图的预测正确性及真类 logp 增减，构造二值对比标签。MSCL 为三模态之和，CSCL 为两上下文之和，作用于完整融合 hidden。
- **HSCL**：官方 `train_cm.py:344–346` 的上位组合名称，实际由 MSCL+CSCL 构成；没有另一个独立的 HSCL loss/权重需要重复叠加。
- **CL/courselearning**：这里指 Curriculum Learning（对话级课程采样），不是又一个额外分类 loss。分类项已独立存在。
- teacher 是每个 epoch 开始时复制的当前 CMERC eval/no-grad 快照；用于课程难度的 paired M³Net 是另一份 Train-only 离线来源。两者不能混为同一“teacher”。`hybrid_feature_reproduction/train.py:364,374,402`。
- 移除视图的LYX改动需单独记录：`audio_visual_reconstruction/downstream.py:66` 的文本均值仍包括矩形Padding；`:69` 的音/视觉均值使用真实观察数分母，保持缺失位置无效。官方移除音/视觉使用完整矩形的时间均值（CMERC815 train_cm.py:240），因此在缺失或变长批次中不是完全相同的干预。此为控制缺失观察的有意适配。
- teacher本epoch内保持期初权重且处于eval模式，学生Clean前向在train模式、带Dropout；因此CC差值同时含输入移除、快照时差和Dropout差异。官方代码同样采用期初快照/学生train组合（815 train_cm.py:180–190），不是LYX新增，但不能将训练CC每一个差值解释成纯输入敏感性。

### 4.2 梯度并未整体失效

本轮对实际 `training_loss` 注入6条合成样本（含缺失观察和混合二值标签），原始项与对融合 hidden 的梯度范数：

| 项目 | 原始 loss | 梯度L2范数 | 乘 IEMOCAP 权重后的梯度范数 |
|---|---:|---:|---:|
| Classification | 1.379120 | 0.314416 | 0.314416 |
| CC | 12.440347 | 9.654265 | 0.048271 |
| MSCL | 18.134219 | 6.384537 | 0.319227 |
| CSCL | 1.650002 | 5.335669 | 0.266783 |

所有值有限且非零；teacher视图梯度均为 None；总目标梯度有限非零。官方 `with torch.no_grad(): ft_scl = hidden` 只是引用已有 hidden，**赋值不等于 detach**；不能仅凭该代码行声称对比损失不反传。

限制：这证明当前函数的合成可微性和非零梯度，不证明历史所有真实 batch 的逐项梯度尺度均正常；旧日志主要记录各项 loss 均值，没有完整 per-component 参数梯度档案。不能把本次合成范数作为20次历史训练的梯度实测。

### 4.3 CC 数值尺度与SCL退化（SRC-03、SRC-04）

- 在五个视图的真类logp与Clean精确相等时，当前`changed>=base`分支使CC值为0但梯度不为0。本轮夹具得到rank=0、hidden梯度范数9.899274。官方同样使用`<=`进入差值分支；这是继承的折点次梯度选择，不自动判为致命错误，也说明单看loss数值不足以判断更新是否生效。
- CC 为 eligible utterance×view 的**求和**，分类和 SCL 为均值。复制同一组已计算比较项后，CC 从12.440347精确加倍为24.880694。实际有效话语数、对话长度和缺失模式改变都会改变它相对分类项的作用，不宜把固定系数误读为固定梯度比例。
- CKSCL 对特征先L2归一化，temperature=0.07，正类比较加1e-7，按二值标签支持数逆频加权，见 cmerc_adapter.py:158。
- 合成2个样本且二值标签相反时，loss=32.236191但梯度=0；没有真正同类正对，epsilon比值为常数。单一二值类别时，loss≈−1e-7且梯度≈0；单样本显式返回0。
- 这不是所有训练都退化的证据；应在下一阶段日志中记录每个视图的二值支持数、可用正对、每项加权梯度，而不是见到“大loss”就认定作用很强，或见到零梯度就断言loss未启用。
- 当前是FP32。若未来改用FP16，`exp(sim/0.07)` 的理论最大值约1.6e6超过FP16有限范围，需先做稳定性改造/验收；本次未改变精度。

## 5. MELD 分类目标的已证实异常（SRC-01，正式重训前需明确修正协议）

实际 `downstream_v2/objectives.py:15–24` 忠实复现官方 M³Net `model.py:15–50` 以及官方CMERC同名FocalLoss：令 `l=log_softmax(z)`，

`L_legacy = −mean_over_samples_and_all_classes((1−one_hot(y)×l)^2.5 × l)`。

这个实现把 **logp** 而非概率放入调制因子，且把**非真类的logp也作为负项惩罚**。它不等于常规定义 `−(1−p_y)^γ log(p_y)`。例如七类情况下真类logit=10、其它=0：

| 指标 | 发布/当前legacy实现 | 常规target-only focal |
|---|---:|---:|
| p_true | 0.999727675 | 同一输入 |
| loss | 8.571700960 | 3.333248e-13 |
| ∂loss/∂z_true | +0.856870479 | −1.166365e-12 |

最小化legacy目标会在高置信正确样本上**降低真类logit**；当p_true→1时，非真类logp→−∞使legacy loss发散。异常是数学与当前可执行实现共同证实的，不是由历史Test误差反推。

归类：**继承的实现/目标定义问题**，不是LYX误把正确官方Focal实现改坏。它可以造成MELD置信度偏低，CC又倾向提升被移除视图超过的真类概率，因此两者竞争是解释MELD ECE方向的可检验机制；但本阶段不读取Test标签，没有识别历史ECE差异的因果占比。

正式重训前应在新协议中明确“legacy复现”还是“纠正focal/改交叉熵”目标；若修正，两模型必须同时应用、独立重新选模，保留历史结果作为legacy参照。不能单独改CMERC损失后把差值全归给CMERC模块。本轮不修改原实现、不训练任何纠正版本。

## 6. 官方原始训练入口并非可以直接照搬的正式协议（SRC-05）

- M³Net `train.py:467–508` 使用 `valid=0.0`，逐 epoch 计算Test并依据Test F1更新best。
- CMERC固定提交 `train_cm.py:737–773` 同样逐epoch访问Test并追踪最大Test F1。
- LYX实际循环 `hybrid_feature_reproduction/train.py:398–427` 只加载Train/Validation，按完整Validation W-F1严格大于时更新，平分保留最早epoch；`:107` 的 `load` 拒绝Test角色。

LYX的Canonical划分、冻结Test屏障、Validation选模是明确正确且应保持的协议修正。审计只阅读上述官方代码，没有执行其数据加载器或训练入口。

## 7. 标签策略关联问题与下一阶段界限

`hybrid_feature_reproduction/data.py:206` 在对齐时明确要求发布缓存标签等于 `0 if canonical_target<0 else canonical_target`；`:362` 的Train选择cache_labels，`:395–396` 的监督mask从该已映射标签是否≥0构造。因此canonical未知标签被作为类别0监督的代码流成立；具体51条IEMOCAP Train计数由FEATURE_INPUT_AUDIT实测。该标签策略还传播到CC、SCL二值标签及paired M³Net课程难度，是正式重训前应修复/版本化的监督政策问题。保留其话语上下文位置，以canonical known-label mask屏蔽监督，而不是删除整条话语。

## 8. 对 F1 接近与正式重训的判断

**已证实：**两模型当前backbone、参数形状、同Seed初始化和输入处理相同；CMERC多出有效的CC/MSCL/CSCL训练梯度及前期课程采样。课程在IEMOCAP Epoch7、MELD Epoch3已达到100%，其后大多数80/40轮使用完整成员集合。

**可以解释但尚未识别因果：**分类项、共享结构、同输入、快速结束的课程增长，允许F1接近；CMERC优化目标包含置信度与表示结构，本来就没有保证W-F1必然提高。固定lr=1e-4是否限制优化、CC/contrast权重是否合适，应由后续Train/Validation受控实验检验。没有证据允许写成“CMERC的loss没开所以等于M³Net”。

**结论：**当前源码具备可复核的legacy运行能力，但不应不加说明地直接启动一轮“已纠正的正式重训”。先固定监督掩码政策、明确MELD分类目标，再预注册是否保持padding兼容路径以及必须新增的loss/梯度诊断。Phase1止于审计，本轮不做任何实现修复或训练。

## 9. 哈希索引

以下SHA为实际读取的本地文件字节值（保留CRLF等字节差异）。官方逐文件SHA与相同/不同标记见SOURCE_EVIDENCE.json；官方源码的行号按固定提交读取，不能与当前添加causal分支后的行号混用。

| 当前实际文件（相对 /data2/yb/paper/lyx-msa/CMERC） | 行数 | SHA-256 |
|---|---:|---|
| `model.py` | 872 | `ee84329b800e37a8ac652b58aa6f0fc3dee47cb2cf38feda14f5c0de26ec9a82` |
| `model_cm.py` | 1605 | `94acf11e2e9edd1bcd98049eb12d85b3604f8d71d46f64f0c3b8b9837fa12625` |
| `model_hyper.py` | 395 | `fb9ef2ee268afa697474c9199d2136a7519b5226adb4abeec4a9cf1aea678aba` |
| `model_GCN.py` | 543 | `830d401ff3e4b30298199b927a0bad3a9056400429506abcc2d66a7db8b76f9f` |
| `high_fre_conv.py` | 42 | `f4414c019ca7f656a662698bb9615bf15ac6325a73caa06ff487e158f58f39df` |
| `HypergraphConv.py` | 180 | `9297a572e1763a74c7984eb75dfb15fa8143bf131a44cf50433c307ef7f3b5d2` |
| `clloss.py` | 352 | `012c5d08f51eaaa99bdbd10d61e3d108275bf3dd44e42767b2e186e5be72ec3f` |
| `train.py` | 553 | `35a18a2bf33d8e3e0d8459955b1f0ce525d4f28970f9af801fb27087bcf02ad7` |
| `train_cm.py` | 1349 | `876aaa75b7008b13921bfb330c7681f8db052c50d52aa9ac00f36dd910a670a9` |
| `dataloader.py` | 230 | `aac4d51791055fc0ec4176293dd37aa050df84e736fb9d0639dc4938bf67ebcf` |
| `downstream_v2/m3net_adapter.py` | 145 | `bcb498c01d021b4fcc89e17e89880bf0836fbb7febb266a64096551e83e75cf4` |
| `downstream_v2/cmerc_adapter.py` | 206 | `7707cc8cef7a8afb937b59c19d97d23e70bc6177f25bc1dad7e4510fed7b59cf` |
| `downstream_v2/cmerc_graph.py` | 130 | `22b8ba129db21e5f6d4c0238b64db9a3982fb7554bce9f5c6f4d3296cc61d7df` |
| `downstream_v2/objectives.py` | 24 | `1980dc8738b83b1b16aaa97e9f4d2a16effcf6b59a951bf55f0059c5f6946f63` |
| `downstream_v2/data.py` | 238 | `456e338e8c514f1576faf6d9fea09d6558319a60341c62f6bc7f9112311f30c4` |
| `downstream_v2/run.py` | 300 | `855fdd02b91ec0c5f7e46f87d012df7fe4c4c11be5abc6a274931f425bb7d8c4` |
| `downstream_v2/protocol.json` | 24 | `08a44a0dd730f50dd7a8b771ce505dfdf67975f389db7e624f637ca7d0dce48b` |
| `official_iemocap_reproduction/adapters.py` | 121 | `fa9d96b16e11c7498fb2d0233a5b34c28a270754268781f5ab7011e688853070` |
| `official_iemocap_reproduction/train.py` | 234 | `1de3bfd2134ef2ac26329303be140ed31af7854c9bb6dff363973092a148be72` |
| `hybrid_feature_reproduction/adapters.py` | 70 | `f4f70a011fce015df9cf816b3baf9253de06851f6d788a8124ad2ceadf25669b` |
| `hybrid_feature_reproduction/train.py` | 492 | `3106d1b9240bab57ac2bc1b5cf49d030caa17b78bba104c87b5643fa72ae5c4d` |
| `hybrid_feature_reproduction/data.py` | 446 | `c2db7bb8b52e3afd8b6219869d8b032d9a3e48a119af4737b86b746fbe56b959` |
| `audio_visual_reconstruction/downstream.py` | 390 | `9d7b9f3a4616839a29e677c2eb466fbd4b6f1b69fb08a549ca1fe9de52340e89` |
| `audio_visual_reconstruction/downstream_data.py` | 219 | `489af893539a08d3c6ef74ccac30d7bfc130ce3fa28207172d313f35cf6f442f` |
| `meld_scaler_ablation/downstream.py` | 163 | `e742d29512808ee1f26617766d75aa76e1f6e077f731bf0b3bc71a80137e13a6` |

## 10. 可复核命令

从已有环境运行以下命令，只构造合成CPU张量与随机初始化网络；不读取数据集或checkpoint、不执行optimizer step：

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
experiments/baseline_retraining_20261211/phase1_audit/source_probes.py \
/tmp/phase1_source_probe_replay.json
```

脚本的来源根目录显式固定为现有LYX仓库，不在稀疏审计worktree中复制模型、数据或大型文件。重新运行可指定新的小JSON收据路径，避免覆盖原有审计证据。CPU探针没有进行Test前向。
