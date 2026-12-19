# Phase 2.6 IEMOCAP 自建 D 特征学习率策略

基线提交 0003c6c2a7262598c8d346a02b75511373b268f8。仅 IEMOCAP，Seed 20261203、20261205、20261207。A 为历史固定 LR 1e-4（M³Net Phase 2.2，CMERC Ranking MEAN Phase 2.5）；原始 SUM 仅作历史参照。核验 A 的实际配置、特征、数据、源码、Checkpoint、Difficulty、选模收据及有效性后才复用。B 固定 LR 2e-4；C 使用 Adam 初始 LR 2e-4，CosineAnnealingLR(T_max=80, eta_min=1e-6)，每轮所有更新及评价完成后 step 一次。第 1 轮实际训练 LR=2e-4，第 80 轮训练 LR 按 t=79 的余弦值，最后 step 后为 1e-6；记录实际训练与 step 后 LR。B、C 各三个 Seed、两个模型，合计 12 个新运行，从头训练 80 轮。CMERC 使用 Phase 2.5 按五视图合格监督对数归一化 Ranking，权重保持 0.005。其他损失原样保留，MSCL/CSCL 均 0.05。

Canonical Train 5163 条上下文、5112 已知标签监督，Validation 647 条上下文、646 计分。固定重建 D 特征、Adam WD=3e-5、Batch16（历史 capacity 规则）、FP32、Dropout=0.5、原 cuDNN GRU、原发布顺序、缺失模态与已知标签规则。每轮入口/Validation 原 RNG 重置。CMERC 课程使用相同 Seed 已冻结 M³Net Difficulty；各条件的 Epoch-start Teacher 构建和更新规则固定，后续 Teacher 继承各自训练轨迹。相同 Seed/模型的初始化、训练顺序、数据及签名核验。历史 M³Net 每轮日志若未记录 Brier 则保留缺测，已选 checkpoint Brier 来自签名历史聚合。所有新条件记录每轮 LR、训练损失、Validation 分类目标及指标，80 轮 Validation W-F1 最早最大值选模；第 71–80 轮为末段。报告成对绝对差、均值与样本标准差，按同 Seed 及同 LR 策略对照。ECE15、NLL、Brier 独立评价。三个 Seed 共享 Dialogue，统计采用描述性分析。

沿用历史本地 TITAN Xp 与 PyTorch 1.13.1+cu117。新运行可在同机同型号健康卡上并发，每个 Seed 的 B/C 及两模型分配到同一物理 GPU；保留设备 UUID 和执行收据。历史 A 使用 GPU0，跨设备浮点差异与原 cuDNN/图累加不确定性在比较中说明。各条件通过真实 Smoke 与来源检查后开始完整训练。仅 Train/Validation；Test、额外学习率搜索、人工审核、Ranking 消融、E2、六 Seed 确认均不在本轮范围内。所有私有 checkpoint 与数据留本地。
