# M³Net / CMERC 实际训练协议审计

本报告只读取现有 Train/Validation 配置、日志、选模与课程难度收据；检查点仅流式计算 SHA-256。没有读取 Test 标签或预测数组，没有模型前向、优化器步、正式训练或学习率搜索。历史 Test 指标属于已有参照，不能用于本报告的配置选择。

## 1. 审计范围与证据强度

已逐一核验 **20 个实际运行**：IEMOCAP D 全重建与 MELD MinMax B 音频 + Visual V0；每个数据集 M³Net/CMERC 各五 Seed `20261203–20261207`。全部 **1,200 条 epoch 记录、500 次实际源码 SHA 比对**通过；全部 20 份最佳/末轮权重哈希、配置、选模、epoch日志的签名一致。10 份 CMERC 课程难度均绑定同数据集、同特征组、同 Seed 的 M³Net 最优权重和 Train Dialogue。

原始登记元数据：`/data2/yb/paper/lyx-msa/CMERC/cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json`，SHA-256：`cb4cf568759644fda5dc7e8d7cacf743b5106f35c16be5b1be4ef5f3be2654a6`。该文件仅用于读取路径、版本与签名，不打开其中指向的 Test 标签/预测。

运行目录：

- IEMOCAP：`/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/av_rebuild_20261204/formal/D/runs/{m3net|cmerc}_IEMOCAP_{seed}/`。
- MELD：`/data2/yb/paper/lyx-msa/CMERC/features_reconstructed_v2/meld_scaler_ablation_20261204/arm_B/D/runs/{m3net|cmerc}_MELD_{seed}/`。
- MELD 路径的 `arm_B` 表示音频 MinMax B 对照；内部 AV 组合仍登记为 `arm="D"`（重建音频 + 重建视觉）。这两个 B/D 属于不同层次，不能把 MELD 当成 AV 对照中的“重建音频 + 官方视觉”B 组。

完整逐 Seed 配置和文件哈希见 [ACTUAL_RUN_CONFIGS.csv](ACTUAL_RUN_CONFIGS.csv)；完整源文件哈希、收据与聚合日志证据见 [TRAINING_EVIDENCE.json](TRAINING_EVIDENCE.json)。这些值来自实际 `effective.json`，不是训练入口默认值。

### 源码签名覆盖边界

500次匹配是20个run各25个**已登记文件**，不代表所有传递依赖均有历史快照。实际`hybrid_feature_reproduction/train.py:24`导入的`official_iemocap_reproduction/train.py`（`official_batches`），以及MELD的`meld_scaler_ablation/downstream.py`入口，都不在这20份`code_sha256`清单中。`model_reference`/`lyx_text_reference`是参考版本，并非本次run完整Git快照；当前`effective.json`没有覆盖完整运行源码的Git commit/未提交diff记录。本轮检查了这些遗漏文件的当前源码与哈希，但不能由此追溯保证它们在每次历史运行启动时逐字节相同。这是溯源缺口，不是已证实的数值错误。下一阶段须把实际入口、动态绑定helper及依赖版本一并冻结。

## 2. 实际生效的共同配置

| 项目 | IEMOCAP（两个模型、五 Seed 均一致） | MELD（两个模型、五 Seed 均一致） |
|---|---|---|
| 特征 | 冻结 COSMIC 文本 `[4,1024]`；重建 IS10 1582；重建 DenseFace V0 342 | 冻结 COSMIC 文本 `[4,1024]`；MinMax+BiGRU 音频 300；重建 DenseFace V0 342 |
| Optimizer / LR | Adam / **0.0001 固定** | Adam / **0.0001 固定** |
| Weight decay | 0.00003 | 0.00003 |
| Batch size | 16 个 Dialogue，上限 952 个真实话语 | 同左 |
| Epoch 预算 | 80 | 40 |
| Dropout | 0.5 | 0.4 |
| GRU | 文本 2 层双向 GRU；`av_using_lstm=False` | 同左 |
| 音/视输入投影 | 线性投影；不额外运行音/视 GRU | 同左 |
| 文本 BatchNorm | 四个 `BatchNorm1d(1024)`，包含 padded B×T 位置 | 同左 |
| Text GRU 处理 | 保留 padded BiGRU，不 pack_padded_sequence | 同左 |
| 图/融合 | hyper / direct / concat_DHT；use_speaker=True，use_modal=False，use_residue=False | 同左 |
| num_L / num_K | 3 / 4 | 3 / 3 |
| 精度 / 线程 | FP32 / 1 线程 | FP32 / 1 线程 |
| 主分类损失 | 固定作者逆类别频率加权 NLL | 发布源码的 log-probability 版本“FocalLoss” |
| Train label_policy | cache | cache |
| Validation 选模标签 | shared_raw_known，646条已知标签 | cache，1109条已知标签 |
| 选模 | 最大 Validation Weighted-F1；完全同分取最早 epoch | 同左 |
| 初始化 | 两模型均独立初始化；CMERC不加载 M³Net 权重 | 同左 |
| 原运行环境 | user23，本地 TITAN Xp；PyTorch1.13.1+cu117 | 同左 |

证据：实际 `effective.json:2–48`；执行入口 `/data2/yb/paper/lyx-msa/CMERC/hybrid_feature_reproduction/train.py:37–47,148–149,361–450`；特征绑定 `/audio_visual_reconstruction/downstream.py:36–59,77–90,104–117`；构建器 `/downstream_v2/m3net_adapter.py:127–140`、`/downstream_v2/cmerc_adapter.py:13–33`；文本 GRU 定义 `/model.py:614–632`、`/model_cm.py:640–658`。以上相对路径统一以 `/data2/yb/paper/lyx-msa/CMERC` 为根。

### 历史环境与本轮探针环境

全部20份实际配置记录历史训练为 **PyTorch1.13.1+cu117**、本地TITAN Xp。它们没有记录每个run实际安装的PyG/torch-scatter/torch-sparse版本，不能把官方requirements的版本号当作这20次运行的已验证安装值。实际配置和历史smoke的Torch版本一致；环境的其余依赖属于尚未完整闭环的溯源项。

本轮源码审计的合成CPU逻辑/梯度探针运行于当前 **PyTorch2.2.2+cu121**，它们只验证当前版本下的边界、梯度连接和有限性，不能作为旧PyTorch1.13.1训练的逐数值重现证据。训练审计脚本自身仅用标准库，不导入Torch；没有安装或修改依赖。Phase2启动前须恢复并固定原训练环境（含PyG扩展版本），或明确登记为版本迁移并先在Train/Validation完成前向、损失、梯度、checkpoint兼容性对照。不能把版本差异与LR/损失改动同时混入同一未声明的新基线。

### LR 与 Scheduler 的确切含义

实际运行只在 `hybrid_feature_reproduction/train.py:148–149` 创建 Adam，`fit:398–441` 中没有 LR Scheduler 创建、`scheduler.step()` 或 `param_groups` LR 赋值。因此证据支持 **固定 LR=1e-4**。没有反序列化 `checkpoint_last.pt` 的 Adam state，本结论以被运行收据逐字节绑定的实际源码和生效配置为依据，不宣称核验了历史每一步的 param_groups。

官方 CMERC 命令的 `--scheduler_steps 1` 是 **课程学习的 epoch 比例调度**，不是学习率调度。LYX以 `course_ratio*epoch` 实现同一比例路线。对应固定官方版本 `HITSZ-HLT/CMERC@815c7c060914f5b55db816c0ba3662b11d08552f` 的 `README.md:49–54,78–83`。

### 预算和上游命令的差异

独立 M³Net 官方 `feiyuchen7/M3NET@4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md:33,37` 对 IEMOCAP/MELD 给出 80/15 轮；CMERC 官方 README 对其 M³Net准备与 CMERC使用 80/40轮。当前 LYX 两模型在 MELD **都使用40轮**，这是已记录的配对协议选择，不能称为对独立 M³Net 15轮预算的逐项复现。该差异未造成两个模型之间的预算不对称。

## 3. 五 Seed 最佳轮次、Validation 得分与优化步数

| 数据集 | 模型 | Seed | 最佳epoch | 选模Validation W-F1（%） | 末轮Validation W-F1（%） | 实际optimizer更新步数 |
|---|---|---:|---:|---:|---:|---:|
| IEMOCAP | m3net | 20261203 | 32 | 67.508716 | 63.633215 | 560 |
| IEMOCAP | cmerc | 20261203 | 43 | 70.784548 | 68.289897 | 541 |
| IEMOCAP | m3net | 20261204 | 60 | 68.603660 | 67.613847 | 560 |
| IEMOCAP | cmerc | 20261204 | 37 | 69.041247 | 67.697192 | 541 |
| IEMOCAP | m3net | 20261205 | 50 | 66.401115 | 60.219842 | 560 |
| IEMOCAP | cmerc | 20261205 | 46 | 62.710075 | 62.282751 | 541 |
| IEMOCAP | m3net | 20261206 | 70 | 71.009777 | 69.262059 | 560 |
| IEMOCAP | cmerc | 20261206 | 58 | 69.212313 | 66.633548 | 541 |
| IEMOCAP | m3net | 20261207 | 20 | 71.242583 | 66.242718 | 560 |
| IEMOCAP | cmerc | 20261207 | 71 | 68.049100 | 66.080125 | 541 |
| MELD | m3net | 20261203 | 9 | 64.088757 | 60.284259 | 2600 |
| MELD | cmerc | 20261203 | 11 | 63.750574 | 61.601165 | 2548 |
| MELD | m3net | 20261204 | 6 | 64.066736 | 61.175865 | 2600 |
| MELD | cmerc | 20261204 | 19 | 65.545783 | 62.626845 | 2548 |
| MELD | m3net | 20261205 | 8 | 64.490293 | 61.231929 | 2600 |
| MELD | cmerc | 20261205 | 11 | 64.697174 | 61.717848 | 2548 |
| MELD | m3net | 20261206 | 15 | 63.659501 | 62.762986 | 2600 |
| MELD | cmerc | 20261206 | 15 | 64.232594 | 60.824889 | 2548 |
| MELD | m3net | 20261207 | 20 | 64.530268 | 61.878696 | 2600 |
| MELD | cmerc | 20261207 | 16 | 64.506892 | 59.653177 | 2548 |

| 数据集 | M³Net 选模Validation W-F1均值±样本SD | CMERC 选模Validation W-F1均值±样本SD |
|---|---:|---:|
| IEMOCAP | 68.953170 ± 2.132641 | 67.959457 ± 3.093748 |
| MELD | 64.167111 ± 0.357146 | 64.546603 ± 0.662358 |

上述为同一 Validation 上选中最优轮的分数，带有选模乐观性，不是新的独立验证成绩。每份选模记录均可从完整日志复算：严格 `>` 更新，首次达到最大值的轮次与 `selection.json` 完全一致。MELD多数种子最佳轮在6–20轮而末轮变差，说明训练预算内存在Validation回落；不能仅凭此把“epoch太少”或“LR太低”当成已证实原因。

## 4. CMERC 损失和课程学习是否真实启用

| 项目 | IEMOCAP CMERC | MELD CMERC | 实际作用 |
|---|---:|---:|---|
| CC / rank_weight | 0.005 | 0.002 | 五路移除比较下真类 logp 正增量之和；按eligible真实话语求和 |
| MSCL / mscl_weight | 0.05 | 0.15 | Text、Audio、Visual三项监督对比损失之和 |
| CSCL / cscl_weight | 0.05 | 0.15 | intra/inter两项上下文对比损失之和 |
| HSCL | MSCL + CSCL | MSCL + CSCL | 层次对比学习的组合名称，没有另加一个独立“HSCL权重” |
| CL / courselearning | 初始每轮比例0.15 | 初始每轮比例0.4 | 根据同Seed M³Net的Train-only难度由易到难扩大训练Dialogue集合，不是加到loss的标量项 |

总目标为 `classification + rank_weight*rank + mscl_weight*modal_contrast + cscl_weight*context_contrast`。M³Net走 `teacher is None` 的主分类损失分支，即使其共享配置JSON含辅助系数，也没有误开启CMERC辅助损失。证据：`downstream_v2/run.py:119–123`、`downstream_v2/cmerc_adapter.py:174–193`、`official_iemocap_reproduction/adapters.py:94–102`。本报告把CL解释为课程学习；若其他材料用CL表示Contrastive Learning，应对应MSCL/CSCL，不得重复计权。

当前CMERC独立初始化，只用配对M³Net生成**课程排序**。损失比较视图来自每个epoch开始时复制当前CMERC的冻结、eval模式快照；不把 M³Net 的预测作为每步辅助视图。证据：`hybrid_feature_reproduction/train.py:295–333,361–403`。10份Difficulty都仅含Train的108/1038个Dialogue，教师最佳权重、选模签名、当前特征摘要与当前Seed全部一致。

实际课程比例与预算：

- IEMOCAP CMERC epochs1–7：比例0.15、0.30、0.45、0.60、0.75、0.90、1；分别16、32、48、64、81、97、108个Dialogue。M³Net每轮108个。全程CMERC541步、M³Net560步。
- MELD CMERC epochs1–3：比例0.4、0.8、1；分别415、830、1038个Dialogue。M³Net每轮1038个。全程CMERC2548步、M³Net2600步。
- 课程扩展本来会改变总优化步数；这是显式算法差异。不能在不更改协议的情况下暗中延长某一模型训练来“补齐”步数。

### 实际辅助项数值尺度

下表覆盖五Seed全部epoch日志；为系数乘上原始日志项之后的范围，**不是梯度范数**。

| 数据集 | 加权CC范围 | 加权MSCL范围 | 加权CSCL范围 | 总辅助项/主分类损失范围 |
|---|---:|---:|---:|---:|
| IEMOCAP | 0.201326–2.019840 | 0.176862–0.374868 | 0.114512–0.253289 | 0.513949–3.027000 |
| MELD | 0.050013–0.144025 | 0.499601–1.048964 | 0.338141–0.483471 | 0.226838–0.573952 |

全部600条CMERC epoch日志的总目标均可按对应系数重建，最大绝对差 `3.576279e-7`（float32分量加权/均值舍入量级）。辅助项持续非零，排除了“F1接近是因为CC/SCL都没有执行”这一解释。IEMOCAP的CC可明显大于主分类损失，MELD主分类损失的数值尺度又不同；因此不能只按0.005/0.002等系数大小判断哪库的校准约束更弱。

梯度证据边界：四个模型×数据集组合均复用了Seed20261203的历史stress smoke，具有`finite_backward=true`及Adam/RNG/epoch完整恢复证据。其他Seed复用同输入/代码的smoke门禁，而不是每个Seed独立的逐项梯度验收。正式训练循环检查loss有限，但未保存CC、MSCL、CSCL各自对骨干参数的梯度范数或梯度夹角，不能宣称每项在全部训练步始终有正常有效梯度。下一阶段先加入只读/无更新的Train批次逐项梯度检查和日志，再决定是否调整权重。

## 5. 已证实问题、继承行为与待验证假设

### 5.1 IEMOCAP历史未知监督策略：必须在新训练前明确修复

源码确认：Train加载 `cache_labels`，而 `masked_labels` 仅在Validation选模时启用；`label_mask = labels >= 0`。实际Train数组核验已确认 **51条IEMOCAP规范未知标签(-1)在同位置被缓存映射为类别0**。真实`data.prepare(train,D)`和collator资格探针进一步确认：这51条均被`umask & label_mask`接纳。所有实际运行日志的full-Train监督数为IEMOCAP5163和MELD9989，而IEMOCAP规范已知Train标签只有5112条。故这是已证实的监督资格问题，不是根据总数猜测；完整数组/真实loader证据见 [FEATURE_INPUT_AUDIT.md](FEATURE_INPUT_AUDIT.md) 和 `FEATURE_EVIDENCE.json` 的 `runtime_loader_probe`。CMERC早期课程只使用子集，因此不能把51条误标说成每一个早期epoch都完整参与；课程饱和后的全Train阶段则包含全部51条。Validation选模仍正确排除了1条未知标签，计分646条。

受影响链路包括主分类损失、CC的真类logp和正确性比较、MSCL/CSCL的监督目标以及M³Net课程难度计算：`hybrid_feature_reproduction/data.py:362,395–396` → `downstream_v2/run.py:119–123` → `cmerc_adapter.py:142–154,184–193`；Difficulty经`official_iemocap_reproduction/adapters.py:105–115`使用同一标签与资格。需要用Canonical已知标签控制所有这些监督路径，同时保留未知话语作为无监督上下文观察，不删除特征位置。旧权重和旧Test结果保留历史身份；修正后必须重新生成Train-only难度和新实验记录，不能加载旧难度冒称同协议。

### 5.2 已继承的BatchNorm、Padding、随机数行为

文本BatchNorm把padded位置纳入统计；双向GRU不打包，真实话语的反向状态可受尾部padding长度影响。此为实际前向路径，亦需与官方源码分别比较，不能把所有padding都说成已正确消除。M³Net与CMERC共享相同处理和同一Validation批次规则，因此不能据此直接归因两模型的ECE差异。详见 [SOURCE_CODE_AUDIT.md](SOURCE_CODE_AUDIT.md)。

每个epoch训练前及验证前均按同一Seed重置Python/NumPy/Torch/CUDA RNG。IEMOCAP在课程饱和后固定顺序，MELD每epoch重置后使用同样的SubsetRandomSampler路线；不会形成通常意义上每轮独立随机洗牌/Dropout随机序列。上游训练函数也重置随机种子，该行为应记录为继承的复现选择。若改成seed+epoch，应作为新协议/单因素Validation对照，不能无记录地混入旧基线。

### 5.3 主损失实现及类权重

MELD使用 `-mean((1-one_hot(y)*logp)^2.5 * logp)`，而非通常基于真类概率的 `-(1-p_y)^gamma*log(p_y)`。这由 `downstream_v2/objectives.py:22–24` 和被运行哈希绑定的官方损失路线确认。它影响主损失尺度，可能影响置信度分布，但在没有受控Validation对照前，不能断言它就是MELD ECE差异的原因。是否将其保留为legacy复现对照、另建正确标准Focal对照，须下一阶段明确决定；不能只替CMERC静默换损失。

IEMOCAP分类权重固定为作者类先验的倒数 `(0.086747,0.144406,0.227883,0.160585,0.127711,0.252668)^(-1)`，不是按当前LYX Train重新估计。应在修正未知监督后核验与当前Train类别频率的差异；若改为Train-only权重需声明新实验，不能把不同加权规则的模型当作同协议直接比较。没有证据据此指认当前Test泄漏。

### 5.4 F1几乎一致的解释边界

两模型共享输入、图骨干、主分类损失和主要优化器配置，CMERC增加课程、CC与HSCL，故分类F1均值接近本身不证明实现失败。IEMOCAP的选模Validation上CMERC均值还低约0.994个百分点，MELD高约0.379个百分点；没有跨库稳定的分类优势。已证实辅助项执行且非零，但仍可能存在主要改善置信度、条件特征限制、课程/随机序列、未知监督污染或损失权重影响。这些为待验证机制，不是已证实因果结论。不得用已披露的历史Test结果继续挑损失或LR。

## 6. 后续学习率搜索与损失配置建议（仅方案，本阶段未执行）

1. **先过修复门禁。** 恢复并锁定历史训练环境，或先完成明确登记的版本迁移验证。统一Canonical已知监督mask，并传播到分类、CC、SCL和Train Difficulty；确认只读实际输入完全来自冻结重建版本。保持全部话语键、缺失掩码、特征数值与来源哈希不变。用Train/Validation小批次检查每项梯度有限、未意外detach、参与预期参数，并记录raw/scaled loss、eligible样本数和梯度范数。
2. **先复现一条新参考运行，再搜LR。** 在新目录对固定Seed20261203记录修复后的两模型配置。保留IEM80/MELD40轮预算、Batch16、WD3e-5、当前Dropout/GRU/BN/图深度；不同时搜索LR、Scheduler、loss weight和padding处理。Seed仅作工程筛选，不能用单Seed宣布研究增益。
3. **LR粗筛候选建议 `{3e-5, 1e-4, 3e-4}`。** 每个数据集、每个模型单独在Validation W-F1下选择；主参考仍为1e-4，所有候选相同预算/选模/种子/特征。若最优落边界，再预先定义扩展一级；本建议是后续计划，不是已运行或已验证的最优范围。
4. **多Seed确认。** 冻结粗筛规则后，将选中LR及1e-4参考在原五Seed确认；若预算允许直接对3个LR跑全五Seed能避免单Seed筛选不稳定。报告均值、样本SD和逐Seed配对，不把共享Dialogue的五Seed当独立数据样本宣称显著。训练checkpoint仍按Validation W-F1选择，ECE作为独立诊断，不能事后切换选模指标。
5. **Scheduler另作单因素验证。** 当前并无LRscheduler，先保留固定LR。若将来加Plateau/cosine等，必须固定由Train/Validation决定的规则与相同budget，不能把官方`--scheduler_steps`误当现成的LR配置。
6. **损失权重暂不凭Test改动。** 当前CC/MSCL/CSCL都启用，应先修复监督与检查梯度，再在Validation上比较CC-only、HSCL-only、课程-only等预先指定对照。IEMCC是batch内SUM，数值可占主导；若想改成按eligible数归一化，需重定义相应权重并标明新目标。标准Focal修正需两模型同改后单独评估，不能和LR搜索一起改变多项。
7. **本阶段结束即停止。** 历史Test已披露，仅保留参照；本Phase1不启动训练或搜索，也不为未来搜索读取Test标签、前向或重选旧checkpoint。

## 7. 来源与校验

下表列出关键执行源码的当前SHA；20个运行各自25份源码签名均已逐一吻合。

| 源文件（根目录为 `/data2/yb/paper/lyx-msa/CMERC`） | SHA-256 |
|---|---|
| `hybrid_feature_reproduction/train.py` | `3106d1b9240bab57ac2bc1b5cf49d030caa17b78bba104c87b5643fa72ae5c4d` |
| `hybrid_feature_reproduction/data.py` | `c2db7bb8b52e3afd8b6219869d8b032d9a3e48a119af4737b86b746fbe56b959` |
| `hybrid_feature_reproduction/adapters.py` | `f4f70a011fce015df9cf816b3baf9253de06851f6d788a8124ad2ceadf25669b` |
| `official_iemocap_reproduction/train.py` | `1de3bfd2134ef2ac26329303be140ed31af7854c9bb6dff363973092a148be72` |
| `official_iemocap_reproduction/adapters.py` | `fa9d96b16e11c7498fb2d0233a5b34c28a270754268781f5ab7011e688853070` |
| `audio_visual_reconstruction/downstream.py` | `9d7b9f3a4616839a29e677c2eb466fbd4b6f1b69fb08a549ca1fe9de52340e89` |
| `audio_visual_reconstruction/downstream_data.py` | `489af893539a08d3c6ef74ccac30d7bfc130ce3fa28207172d313f35cf6f442f` |
| `downstream_v2/run.py` | `855fdd02b91ec0c5f7e46f87d012df7fe4c4c11be5abc6a274931f425bb7d8c4` |
| `downstream_v2/cmerc_adapter.py` | `7707cc8cef7a8afb937b59c19d97d23e70bc6177f25bc1dad7e4510fed7b59cf` |
| `downstream_v2/objectives.py` | `1980dc8738b83b1b16aaa97e9f4d2a16effcf6b59a951bf55f0059c5f6946f63` |
| `downstream_v2/m3net_adapter.py` | `bcb498c01d021b4fcc89e17e89880bf0836fbb7febb266a64096551e83e75cf4` |
| `downstream_v2/protocol.json` | `08a44a0dd730f50dd7a8b771ce505dfdf67975f389db7e624f637ca7d0dce48b` |

可复核命令：

```bash
python experiments/baseline_retraining_20261211/phase1_audit/audit_training.py \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --output experiments/baseline_retraining_20261211/phase1_audit
```

该脚本不导入Torch、不反序列化模型/NPZ/PKL、不运行训练；仅对既有最佳/末轮检查点流式求哈希。它重新核验实际生效配置、完整日志、最优轮、配对教师和历史smoke证据。运行结果：`TRAINING_AUDIT_PASS 20 runs, 1200 epoch records, 500 source hash checks`。
