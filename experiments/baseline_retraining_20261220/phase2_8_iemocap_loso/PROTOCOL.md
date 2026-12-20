# Phase 2.8 IEMOCAP Leave-One-Session-Out 下游诊断

研究问题：在冻结自建 D 特征和当前训练协议下，M³Net 与 CMERC 在下游未见 Session 上的分类与校准表现如何，是否能解释原 Canonical Validation 与 Session 5 历史 Test 表现的差异。

固定 Session 1–4 的 Canonical Train+Validation 并集（120 个 Dialogue，5810 条上下文，5758 已知标签）。四折分别把一个 Session 整体作为 Validation，其余三个为 Train。每折统一使用 Phase 2.3–2.6 预设的三个 Training Seed 20261203、20261205、20261207，两模型各 80 Epoch，共 24 次新训练。同一 Fold、Seed 两模型以相同初始化规则、特征、监督标签、对话内发布顺序、RNG、设备和容量规则运行。所有 Fold 和 Seed 报告。固定原始 Ranking SUM 0.005、MSCL/CSCL 0.05、Adam LR1e-4 WD3e-5 Batch16 FP32 Dropout0.5、原 cuDNN GRU、原有 BN/Padding、原 course ratio 0.15。每个 CMERC Fold/Seed 从该 Fold/Seed 新训练并选出的 M³Net 生成 Train-only Difficulty。保留未知话语位置但不监督。

确定性对话遍历为原 Canonical Train 列表后接原 Canonical Validation 列表，按 Session 归属筛选，话语内顺序不变。按原始 Batch16 分组；预检并统一保证原图容量952，若某个名义分组超容量，仅按成员原顺序拆成容量内子批，记录实际分组、拆分发生次数与有效优化步。若无超限则沿用原 batch 分组。新训练保留模型选择口径：每个 held-out Session 的 Validation W-F1 首个最大值，ECE/NLL/Brier 不参与选模；末十轮固定 71–80。held-out Session 参与 checkpoint 选择，因此结果是验证表现，不能视为独立 Test。以 fold 内同 Seed 结果配对，汇总全部 12 配对及四个 Session 的 Seed 均值，报告改善次数、标准差、跨折方向；不把 12 次当独立数据集样本，也不与原 Canonical 绝对指标作因果差值。四张本地同型号 TITAN Xp；独立链可并行，每对固定同一物理 GPU，记录实际 UUID。真实 Smoke、签名验证和完整运行。

重要限制：本轮保持既有 D 特征数值冻结。COSMIC 在原 Canonical Train 已知标签上微调并在原 Canonical Validation 选模，IS10 z-score 统计也由原 Canonical Train 拟合。新的 held-out Session 大部分曾参与上游特征训练或统计，因此本实验是固定特征条件下的下游跨 Session 验证，不具备严格端到端独立未见说话人评价的含义。记录每个 held-out Session 来自原 Train/Val 的数目、已知标签监督暴露数。未来若需要全流程独立泛化，须另做 fold-specific 特征提取与拟合。此次不重新提取特征、不用官方特征值、不访问 Session 5 的 Test 数据、标签、预测或前向，不做其他训练搜索或校准拟合。
