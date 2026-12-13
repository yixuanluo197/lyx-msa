# Phase 2.3 IEMOCAP CMERC 训练稳定性与梯度几何

Phase 2.2 的六 Seed CMERC Validation W-F1 为 68.96±2.79%，ECE15 为 10.10±3.46%。这里复查三种可能影响训练轨迹的机制：课程在早期选择的对话、同种子 RNG 重置与 CUDA 累加、分类和辅助梯度的局部方向。

已复用 Phase 2.2 的 [FINAL_REPORT](../../baseline_retraining_20261211/phase2_2_seed_and_meld_visual/FINAL_REPORT.md)、[IEMOCAP_SOURCE_MANIFEST](../../baseline_retraining_20261211/phase2_2_seed_and_meld_visual/IEMOCAP_SOURCE_MANIFEST.json)、[六 Seed 指标](../../baseline_retraining_20261211/phase2_2_seed_and_meld_visual/IEMOCAP_PER_SEED_RESULTS.csv)及[梯度汇总](../../baseline_retraining_20261211/phase2_2_seed_and_meld_visual/IEMOCAP_GRADIENT_SUMMARY.csv)。

历史 [XP Loss Gradient Audit](../../../experiment_records/02_xp_multiseed/preflight/XP_LOSS_GRADIENT_AUDIT.md) 已在 CPU 合成数据上确认默认非因果 CC/MSCL/CSCL 的梯度连通性，同时记录了条件性的零梯度边界。本轮在真实 Train batch 测参数空间的梯度方向。[Dropout XP10](../../../experiment_records/10_dropout_diagnosis/README.md) 与 [XP11](../../../experiment_records/11_dropout_second_seed_confirmation/README.md) 比较了 MELD 的 0.4 和 0.5。两个 Seed 的最佳 W-F1 上升，末段 W-F1 变化方向不同，验证分类损失均上升。这组 MELD 结果与当前 IEMOCAP 冻结协议不同，不能决定这里的 Dropout 归因。

[原训练循环](../../../baseline_protocol_repair/runner.py#L396)每轮训练前和 Validation 前都用同一个 Seed 重置 Python、NumPy、Torch CPU/CUDA RNG，并设置 cuDNN deterministic 与关闭 benchmark。[实际前向](../../../audio_visual_reconstruction/downstream.py#L39)使用双向 GRU 层间 Dropout 和分类头 Dropout；每批之间不重置 RNG。固定每轮起始 RNG 只约束起点，早期课程集合及 Padding 形状变化会改变后续随机数消耗。cuDNN 标志本身不约束 [图低频算子的四处 index_add_ 调用](../../../downstream_v2/cmerc_graph.py#L52)。

[Ranking 实现](../../../baseline_protocol_repair/objectives.py#L114)对五个视图的真类 log-probability hinge 做求和，分类为带类别权重的 NLL，两个对比损失则分别累加各自视图的对比项。三种模态视图要求该模态有效，两种上下文视图使用真实且标签已知话语。反事实分母为全部符合资格的话语 × 视图对，包含 hinge 为零的合格对。Phase 2.2 所选轮的加权 Ranking 与分类梯度批均范数之比为 2.47–8.19，范数比例本身不包含方向信息。

## 来源和课程稳定性

核验 12 个历史模型的 Checkpoint 字节和选中轮次，六份 Difficulty 均来自对应 Seed 的 M³Net，并由该 Seed 的 CMERC 训练收据引用。三批作业有不同的提交和冻结清单。共同的 204 个冻结路径中，200 个字节一致，差异为三个冻结元数据文件和报告器。实际训练模块、2493 项外部模块哈希汇总、PyTorch 1.13.1+cu117、CUDA 11.7、PyG 2.4.0 及 TITAN Xp GPU0 均一致。生效配置仅 Seed 与阶段标记不同。详见 [SOURCE_ENV_DIFF.csv](SOURCE_ENV_DIFF.csv) 和 [AUDIT_EVIDENCE.json](AUDIT_EVIDENCE.json)。

15 对完整 Difficulty 排序的 Spearman 范围为 **0.357–0.747**，均值 **0.559**。Kendall tau-b 范围为 **0.244–0.549**，均值 **0.401**。第 1 轮各选 16 个对话，交集 **6–12 个**，平均 **8.8 个**，Jaccard **0.231–0.600**。第 7 轮课程饱和，第 20、40、80 轮各对均为 108/108，恢复后的训练顺序也相同。早期训练确实看到了不同对话，晚期不再有对话集合差异。当前数据无法量化早期差异对最终指标的影响。见 [CURRICULUM_STABILITY.csv](CURRICULUM_STABILITY.csv)。

## 首批梯度几何

第 1 轮原始收据对三个 Seed 均记录了 16 个对话和 1 次更新。按原模型初始化、期初冻结 Teacher、同 Seed Difficulty、批次顺序与 Dropout 复现了全部 3 个存在的首批。请求中的第 2、3 批在这一轮不存在，单 Seed 的批间标准差不可估计。历史 loss 重放最大绝对差 4.77×10⁻⁷，原始梯度范数最大绝对差 4.45×10⁻⁵，各视图监督计数精确吻合。加权分量之和相对于总损失梯度的 L2 残差为 1.68×10⁻⁷ 至 2.02×10⁻⁷，符合 FP32 梯度的舍入量级。

| Seed | 有效 Ranking 对 | 分类梯度 L2 | 加权 Ranking L2 | 分类与 Ranking 余弦 | Ranking 总梯度投影占比 | 按有效对归一化后的加权 Ranking L2 |
|---|---:|---:|---:|---:|---:|---:|
| 20261203 | 3547 | 3.2726 | 26.8117 | 0.898 | 89.87% | 0.00756 |
| 20261205 | 3395 | 6.9452 | 73.6055 | 0.955 | 91.32% | 0.02168 |
| 20261207 | 3835 | 2.5261 | 27.2866 | 0.885 | 92.23% | 0.00712 |

投影占比定义为加权分量与总梯度的内积除以总梯度的平方范数。它描述该批反传方向，不是 Adam 参数更新的分解。三批中的 Ranking 与分类方向高度一致，加权范数约为分类的 8.19–10.80 倍。Modal/Context Contrast 两两余弦为 0.968–0.981，各自加权范数小于 0.51。20261205 的有效对更少，Ranking 范数仍更大，按对数归一化后这个差异仍存在，因此样本对数量不足以单独解释三批之间的差异。固定权重直接除以有效对数会使 Ranking 梯度缩小约 3400–3800 倍，仅是局部反事实，没有用它更新模型。见 [逐批结果](GRADIENT_GEOMETRY_PER_BATCH.csv) 和 [汇总](GRADIENT_GEOMETRY_SUMMARY.csv)。

## 同一 Checkpoint 的 RNG 与 CUDA 重放

使用 20261203 的 Validation 最佳 Checkpoint（第 69 轮）和固定 Train 首批。每组重复 5 次，恢复参数、BN buffers 与 Teacher。表中为相对本组第一次的最大绝对差。分项 loss 的最大值可能来自未加权 Ranking，因此另列 Total Loss。

| 条件 | Logits | 最大分项 loss | Total Loss | 参数梯度 |
|---|---:|---:|---:|---:|
| Eval，原 cuDNN | 3.81×10⁻⁶ | 1.53×10⁻⁵ | 0 | 未测 |
| Train，固定 RNG | 1.88 | 10.03 | 0.0554 | 0.412 |
| Train，连续 RNG | 10.43 | 40.35 | 0.224 | 3.41 |
| Eval，局部关闭 cuDNN | 3.81×10⁻⁶ | 7.63×10⁻⁶ | 0 | 4.77×10⁻⁷ |
| Train，固定 RNG，局部关闭 cuDNN | 3.81×10⁻⁶ | 3.05×10⁻⁵ | 2.38×10⁻⁷ | 7.15×10⁻⁷ |
| Train，固定 RNG，局部 warn-only | 1.34 | 6.44 | 0.0352 | 0.683 |

固定 RNG 后，显式分类头 Dropout 在共同非零输入位置的保留决策完全一致，但原后端的 GRU 输出最大差为 **1.77**。局部关闭 cuDNN 后，同组固定 RNG 的 GRU 输出一致。该对照把数量级较大的残差定位到当前 cuDNN GRU 路径。内部 Dropout mask 未直接观测，具体机制及它在完整训练中的影响仍待隔离。连续 RNG 下显式 Dropout 决策也发生变化。

实际图前向捕获的同一条 FP32 `index_add_` 用完全相同的操作数重复 10 次，结果最大绝对差 **6.10×10⁻⁵**，直接证实该路径存在非逐位确定性。它和 GRU 阶段测得的较大差异是两个不同证据。局部 warn-only 提示 CuBLAS Workspace 和 CUDA `bincount` 的兼容边界，退出后恢复原标志。默认 cuDNN GRU 的 eval backward 在历史运行时不受支持，因此 eval 梯度仅在局部关闭 cuDNN 的条件下测量。见 [完整重放记录](RNG_CUDA_REPLAY.json)。

## 下一轮受控实验

1. 用相同初始化和同一数据次序比较原每轮重置与连续 RNG，同时记录 GRU 后端。先做同 Seed 短重放，确认消除内部状态差异的边界，以及 CuBLAS 和 bincount 的兼容性，再决定训练规模。
2. 固定 RNG 方案与模型初始化，比较同 Seed Difficulty 和同一份预冻结 Train Difficulty，量化前六轮课程暴露对最终指标的影响。
3. 固定课程与 RNG，对照 Ranking 求和与按有效对归一化。预先规定尺度匹配对照，并按轮记录相对于分类项的梯度范数和余弦，避免把换分母与整体削弱 Ranking 混为一个解释。

目前可以确认早期课程暴露有差异、固定 RNG 不能逐位重放原 cuDNN 训练前向、三次首批的 Ranking 主导且与分类同向。现有短程数据无法把六 Seed 的 W-F1 或 ECE 波动归因于其中任何一项。本轮验证范围为 3 个内存首批更新与固定 Checkpoint 重放，没有发布权重或启动完整训练，Test 全程封存。

本次新增测试和相关训练／指标回归共 **185 项通过**，包括统计、来源校验、梯度分解、RNG 重放及兼容性处理。原模型文件有一条既有转义弃用警告。
