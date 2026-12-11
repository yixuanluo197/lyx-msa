# M³Net 与 CMERC 基础模型全面审计：Phase 1

**结论：当前代码能够运行和追溯历史 legacy 基线，但不建议原样启动新的正式重训练。** 必须先修正 IEMOCAP 未知标签的监督资格，明确 MELD 主分类损失的兼容/纠正规则，并冻结时序、Padding 与环境协议。不能根据相近的 F1 就认定 CMERC 辅助损失未启用。

本阶段只做审计。没有启动正式训练或学习率搜索，没有读取 Test 标签、Test 概率数组或执行 Test 前向；历史五 Seed Clean Test 结果只作已有参照。没有修改模型源码、特征、权重或历史实验，没有复制数据集或大型二进制。

## 1. 审计对象与版本

| 对象 | 冻结身份 |
|---|---|
| 官方 M³Net | `feiyuchen7/M3NET@4d0fa88cd4f92c72b053527e877763f54e29ccb2` |
| 官方 CMERC | `HITSZ-HLT/CMERC@815c7c060914f5b55db816c0ba3662b11d08552f` |
| 实际本地源码根目录 | `/data2/yb/paper/lyx-msa/CMERC`，工作区 HEAD `05c1789d9e1eeebc23869d55a62f90c2765d35fb` |
| 本次交付基点 | fetch 后的 `origin/main@2d7477e795e1adfeb3d0c7261fcdf007c286b109` |
| 本次独立分支 | `baseline-retraining/phase1-audit-20261211` |
| IEMOCAP 基线 | D：LYX COSMIC 文本 + 重建 IS10 音频 + 重建 DenseFace V0 视觉 |
| MELD 基线 | MinMax B 音频 + LYX COSMIC 文本 + DenseFace V0；内部 AV 路由仍为 D |
| 随机种子 | `20261203, 20261204, 20261205, 20261206, 20261207` |

MELD 的 `arm_B/D` 不是矛盾：B 是音频缩放对照中的 MinMax 组，D 是音频/视觉均用重建值的组合。AV 四组对照中的 B 会使用官方视觉，**本次未使用该配置**。定义证据：`audio_visual_reconstruction/downstream_data.py:14`、`meld_scaler_ablation/downstream.py:21–32`。本文所列源码相对路径统一以实际本地源码根目录为根。

本次交付分支的起点不替代真实运行来源。审计逐一核对了 **20 份实际配置/选模记录、1,200 条 epoch 日志、500 次运行源码签名匹配**，并验证最佳/末轮 checkpoint 文件签名及 10 份配对 M³Net Train Difficulty 来源。没有反序列化 checkpoint 张量。完整路径、值和哈希见 [ACTUAL_RUN_CONFIGS.csv](ACTUAL_RUN_CONFIGS.csv) 与 [TRAINING_EVIDENCE.json](TRAINING_EVIDENCE.json)。

## 2. 关键发现及处理优先级

| 编号 | 已核实事实 | 判断与后续处理 |
|---|---|---|
| F-01 | IEMOCAP Train 共有 5,163 条话语，其中 51 条 Canonical 标签为 −1，却被 `cache_labels` 映射为类别 0；真实 loader/collator 的监督 mask 接纳了全部 51 条 | **正式重训前必须修复。** 统一 canonical known-label mask，传播到分类、CC、MSCL/CSCL 及 Train Difficulty；保留话语作为上下文，不能删除特征行 |
| F-02 | MELD 使用的发布版“FocalLoss”把 logp 放入调制因子，并惩罚所有类别列；高置信正确输入可得到降低真类 logit 的梯度 | **已证实的继承目标异常。** 先决定 legacy 复现还是标准 Focal/CE 新协议；纠正时两个模型同时改，不静默修改旧分数 |
| F-03 | 文本 BN 包含 padded B×T；双向 GRU 不 pack。合成同三条真实输入仅增加零 Padding，eval logits 最大变化约 0.003273 | **已证实的继承行为。** 保留原批次才能复现历史；改成 masked BN/packed GRU 必须作为双方一致的新实现条件验证 |
| F-04 | 发布顺序与签名元数据记录的起始时间不完全单调：IEMOCAP Train/Validation 有 84/13 个相邻 onset 逆序，MELD 为 23/4 | 标签与模态 ID 仍严格对齐，但“保留发布顺序”和“严格时间顺序”是不同语义。须明确下一阶段的排序规则，不能悄悄重排后声称原协议复跑 |
| F-05 | 当前有效性规则仍为官方 valid 元数据与重建 valid 的交集；例如 MELD Train 视觉重建有效 4,012 条，实际使用 2,786 条 | **输入值未混入官方特征**，但保留了官方 mask 依赖和覆盖损失。当前固定基线保持此 mask；独立重建 mask 只能另列未来协议，Phase 1 不扩大覆盖 |
| F-06 | CC/MSCL/CSCL 的系数与日志项均非零；合成函数探针的分项梯度有限、非零 | 排除“辅助损失全部没启用”的解释。历史未记录逐项梯度范数，不能把合成验证当作全部旧训练步的梯度认证 |
| F-07 | CC 是话语×视图的求和，分类与对比项为均值；SCL 缺少有效正对时可能出现大 loss、零梯度 | 先增加 eligible 数、二值支持数、raw/scaled loss 和梯度日志；是否归一化 CC 或调整系数需受控 Validation 实验 |
| F-08 | 历史训练记录 PyTorch `1.13.1+cu117`；当前合成逻辑探针使用 `2.2.2+cu121`；历史 PyG 扩展安装版本未完整记录 | 正式重训前补齐并锁定环境，或明确版本迁移；本次不宣称旧环境逐数值重现，也不安装/变更依赖 |
| F-09 | 官方原训练入口逐 epoch 评价并依 Test F1 更新 best；当前 LYX 真实入口只按 Canonical Validation 选模 | **LYX 已正确修正，应保持。** 不可直接运行官方原入口作为后续正式协议 |
| F-10 | 20 个运行均记录 25 个源码哈希，但遗漏实际使用的 `official_iemocap_reproduction/train.py` 分批 helper 和 `meld_scaler_ablation/downstream.py` 入口；没有完整 run Git commit/diff 快照 | **溯源覆盖不完整。** 500 次匹配只证明已登记清单；正式重训须补齐依赖闭包、环境和完整源码快照，不据此断言旧数值错误 |

关键代码证据：

- F-01：`hybrid_feature_reproduction/data.py:362,395–396`；`downstream_v2/run.py:119–123`；`downstream_v2/cmerc_adapter.py:142–154,184–193`。实际四个 Train/Validation loader 的资格计数见 `FEATURE_EVIDENCE.json/runtime_loader_probe`。
- F-02：`downstream_v2/objectives.py:15–24`；固定官方版本的 `model.py` / `model_cm.py` 中 `FocalLoss`。合成七类输入 `p_true≈0.999728` 时，legacy loss 为 `8.571701`、真类 logit 梯度为 `+0.856870`；常规 target-only focal 接近零且梯度方向相反。
- F-03：`audio_visual_reconstruction/downstream.py:44–50`；`model.py:614–632`；`SOURCE_PROBES.json/padding`。
- F-06/F-07：`downstream_v2/cmerc_adapter.py:138–193`；`hybrid_feature_reproduction/train.py:411–430`；`SOURCE_PROBES.json/auxiliary` 和 `contrastive_corners`。
- F-09：官方 M³Net `train.py:467–508`、官方 CMERC `train_cm.py:737–773`，对照 LYX `hybrid_feature_reproduction/train.py:398–427`。

完整源码、输入与指标证据分别见 [SOURCE_CODE_AUDIT.md](SOURCE_CODE_AUDIT.md)、[FEATURE_INPUT_AUDIT.md](FEATURE_INPUT_AUDIT.md)、[METRIC_AUDIT.md](METRIC_AUDIT.md)。它们区分了官方继承、LYX 修改、实测问题和未经因果验证的假设。

## 3. 重建输入核验

| 数据集/划分 | 总话语 | Canonical 已知标签 | 历史实际监督数 | 重建音频有效 / 当前有效 | 重建视觉有效 / 当前有效 |
|---|---:|---:|---:|---:|---:|
| IEMOCAP Train | 5,163 | 5,112 | 5,163 | 5,163 / 5,163 | 4,887 / 4,878 |
| IEMOCAP Validation | 647 | 646 | 646 | 647 / 647 | 602 / 600 |
| MELD Train | 9,989 | 9,989 | 9,989 | 9,988 / 9,987 | 4,012 / 2,786 |
| MELD Validation | 1,109 | 1,109 | 1,109 | 1,108 / 1,108 | 445 / 421 |

两模型实际输入逐位一致：文本 `[N,4,1024]`，IEMOCAP 音频 `[N,1582]`，MELD 音频 `[N,300]`，两库视觉均 `[N,342]`。**不是早期 IEMOCAP C100 的 100 维配置。** 替换参考归档中官方 A/V 占位载荷为 0 与 37 后，D 路由产生的真实重建张量完全不变；没有反序列化官方 A/V 特征值，也没有把它们传入模型。

身份、标签、说话人、时间戳按同一签名话语键对齐；两库 Train/Validation Dialogue 交集均为 0。动态审计发现少量重复短文本/相同文本向量，不把跨对话重复内容自动认定为划分泄漏。所有最终输入有限，缺失特征和 Padding 零占位正确；模型内缺失投影/图节点也有独立掩码验证。统计归一化只在 Train 拟合，Validation 使用冻结参数；Validation 越界的 MinMax 中间值不会被偷偷裁剪。

这不证明文本/视觉提取器与作者旧缓存完全相同，也不证明所有视觉技术接受都通过了人工匹配审核。当前审计固定已有重建版本，不重新提取或更换 V0。

## 4. 实际训练协议与 F1 接近的含义

| 设置 | IEMOCAP | MELD |
|---|---|---|
| LR / Optimizer / WD | 固定 `1e-4` / Adam / `3e-5` | 同左 |
| Batch / 精度 | 16 Dialogue，真实话语容量上限 952 / FP32 | 同左 |
| Epoch / Dropout | 80 / 0.5 | 40 / 0.4 |
| Backbone | 两层双向文本 GRU + BN，hyper/direct/concat_DHT | 同左 |
| num_L / num_K | 3 / 4 | 3 / 3 |
| CC / MSCL / CSCL | 0.005 / 0.05 / 0.05 | 0.002 / 0.15 / 0.15 |
| 课程比例 | 每 epoch 增长 0.15，第 7 轮全量 | 增长 0.4，第 3 轮全量 |
| 选模 | 最大 Validation Weighted-F1，完全同分取最早轮 | 同左 |

没有学习率 Scheduler；官方 `scheduler_steps` 控制的是课程比例。HSCL 是 MSCL+CSCL 的组合名称，CL 在此处是课程学习，没有遗漏一个额外独立 loss。M³Net 共享配置中出现辅助系数不代表它实际启用，真实分支只有分类损失。

两模型使用相同 backbone、相同输入与同 Seed 初始化规则；合成构造时初始 state_dict 逐位相同。历史 CMERC 是独立训练，未加载 M³Net 参数；配对 M³Net 仅用于 Train Difficulty，训练中的比较视图来自期初 CMERC 自身冻结快照。

历史实际更新步数为 IEMOCAP M³Net/CMERC `560/541`，MELD `2600/2548`，差异来自课程采样。辅助项在 IEMOCAP 可达到主分类 loss 的约 `3.03` 倍，MELD 约 `0.57` 倍；这是标量尺度，不是历史梯度比例。因此 F1 接近可以与有效的校准/表示目标同时存在，但不能据此判定某个损失或学习率已最优。

## 5. 指标与历史 ECE 差异

对 Accuracy、Weighted-F1、固定类别 Macro-F1、15-bin ECE/MCE/RMSCE、正确性 AUROC/AP 和双尺度 CEL 的合成复核共 **9 组通过**；未发现主表计算公式错误。主表按各 Seed 分别计分，再求均值和样本标准差；不把 pooled Seed ECE 替代主表，不把五 Seed 当作独立 Dialogue 样本宣称显著。

以下仅摘录现有历史聚合结果，没有新读 Test 标签或重算真实 Test：

| 数据集 | 模型 | Clean Test W-F1 % | ECE15 % | 平均置信度−正确率（百分点） |
|---|---|---:|---:|---:|
| IEMOCAP | M³Net | 66.60 ± 0.56 | 12.38 ± 5.09 | +11.91 ± 5.77 |
| IEMOCAP | CMERC | 66.00 ± 1.01 | 13.35 ± 2.73 | +12.96 ± 3.04 |
| MELD | M³Net | 64.82 ± 0.75 | 21.41 ± 1.90 | −21.34 ± 1.94 |
| MELD | CMERC | 64.53 ± 0.31 | 14.26 ± 2.49 | −14.07 ± 2.63 |

来源：实际源码根目录下 `reports/baseline_metrics_tables/TABLES.md:9–23,49–65` 和 `reports/clean_e1_confidence_calibration/FINAL_REPORT.md:47–56`，其字节 SHA 见 `METRIC_AUDIT.md`。IEMOCAP 两模型总体过置信，CMERC 稍重；MELD 两模型欠置信，CMERC 较轻，故 ECE 方向有描述性依据。CC 的活跃真类 hinge 倾向提高真类支持度，而 MELD legacy Focal 的高置信梯度可与之竞争；这些是可检验机制，**尚未识别它们对历史 ECE 差异的因果占比**。

CEL 概率总量与 logp 兼容尺度分别报告；AUROC/AP 的正类为 Clean Top-1 正确。RMSCE 是分箱加权误差，不能换成逐话语 RMSE；下游多分类 NLL/Brier 与 E1/E2 正确性二分类目标也不可直接混比。

## 6. 正式重训的必要门禁与保持项

### 必须先解决

1. **监督资格：** 用 Canonical known-label mask 控制全部监督目标。保留未知话语的观察/上下文，重训新的 M³Net 并重新计算只含 Train 的课程难度；不覆盖或冒用旧难度、旧 checkpoint。
2. **主损失协议：** 明确 MELD 是保留 legacy 复现还是两模型共同使用纠正的 target-only Focal/CE。不得只改 CMERC 或与 LR 同时无记录地改动多项。
3. **时序与 Padding：** 写清发布顺序/严格时间顺序、原 BN/GRU/修正 BN/packed GRU 的取舍。若纠正，则双方共同接受相同的新条件；本轮不改模型或重提特征。
4. **环境与工程验证：** 恢复原环境或先完成明确版本迁移。验证实际 Train/Validation batch 的维度、缺失、Padding、无官方值、分项梯度/支持数及完整恢复；本轮合成探针不是全程历史梯度认证。
5. **运行快照：** 扩充已有 25 文件源码签名，包含真实入口、动态绑定 helper 与依赖版本；保存 run 的 Git commit、未提交 diff 和最终配置，补齐历史记录缺少的闭包。

### 先保持不变

固定两库的重建特征文件/哈希、Visual V0、五 Seed、Canonical Train/Validation 成员、完整话语位置、当前交集可用性规则、类别顺序、Validation W-F1 选模/最早同分、历史 Test 封存参照。保持 Adam、WD `3e-5`、Batch16/952容量、FP32、80/40预算、当前 Dropout 与图结构作为单因素比较锚点。

IEMOCAP 旧类权重是作者先验倒数，尚未按新 known-label 计数重估；这属于需声明的目标选择。修正监督后若改为 Train-only 类权重，另记新协议。当前 CC/MSCL/CSCL 系数可先作锚点；不能凭本轮历史 Test 数字直接关掉或调优辅助项。

## 7. 后续学习率搜索建议：仅计划，尚未执行

先完成上述门禁并冻结新参考协议，再进行以下 Validation-only 方案：

1. 两库分别审定 M³Net 参考设置，固定预算、主损失、种子和输入；以 `1e-4` 为现状锚点，预先声明粗筛 `{3e-5,1e-4,3e-4}`。单 Seed `20261203` 只能作预算有限时的工程筛选，随后以五 Seed 确认；资源允许时直接五 Seed 粗筛更稳妥。
2. M³Net 配置选定后，为每 Seed 冻结其新 checkpoint 和 Train-only Difficulty。CMERC 的 LR 对照共享这套已冻结教师/难度，避免每次改变 LR 时同时改变课程来源。若研究联合教师变化，应另列实验。
3. 对 CMERC 使用相同 LR 网格和明确预算，全部按 Validation W-F1/最早同分选模，ECE/NLL/CEL 作为独立诊断。固定教师不代表加载教师参数，CMERC仍按独立初始化规则训练。
4. 如最优落网格边界，先声明下一轮范围再执行；不追加 Test 比较来选 LR。Scheduler、CC 归一化、SCL权重、Padding修正和分类目标的影响分别验证，不与 LR 混成一次无归因搜索。
5. 汇总每 Seed、均值、样本 SD、失败项和梯度资格日志；需要显著性时考虑共享 Dialogue，不能直接把五 Seed 当独立样本。历史 Test 已经披露，不能重新当作未见确认集。

本 Phase 1 **到审计交付为止，不执行以上训练、搜索或修复**。

## 8. 文件与复核

核心报告：

- [SOURCE_CODE_AUDIT.md](SOURCE_CODE_AUDIT.md)：官方/LYX 差异、前向、损失、合成梯度与边界。
- [FEATURE_INPUT_AUDIT.md](FEATURE_INPUT_AUDIT.md)：真实 Train/Validation 输入值、ID/标签/顺序、缺失、泄漏核查。
- [TRAINING_PROTOCOL_AUDIT.md](TRAINING_PROTOCOL_AUDIT.md)：20次实际配置、完整日志与选模。
- [METRIC_AUDIT.md](METRIC_AUDIT.md)：九类指标定义、分母、历史 ECE 差异及推断边界。
- 本总结和 [AUDIT_MANIFEST.json](AUDIT_MANIFEST.json)：判定、范围、来源与文件 SHA 清单。

附加交付仅为聚合 JSON/CSV、独立复核记录与可复现只读/合成审计脚本。具体命令见各分报告；不会上传逐话语标签、文本、完整概率、特征、权重或媒体。
