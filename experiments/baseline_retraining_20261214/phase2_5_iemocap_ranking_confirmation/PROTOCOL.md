# Phase 2.5 IEMOCAP Ranking 完整训练确认

基础提交 1ed3916686e47086bec7e4de53d8905efe7e6af0。固定 Phase 2.2 的 20261203、20261205、20261207，逐 Seed 新训练 CMERC 原始求和与按有效监督对平均两个条件，各 80 轮。复用对应历史 M³Net 已冻结的 best checkpoint、Validation 选模记录与 Train-only Difficulty。

输入为签名 D 自建特征，Canonical Train 5163 条上下文（5112 已知标签），Validation 647 条（646 计分）。Adam、LR 1e-4、WD 3e-5、Batch16、FP32、Dropout 0.5、原 cuDNN GRU、原 Seed-specific Curriculum 与原 RNG 重置机制。严格沿用 Epoch-start Teacher 构建和更新、原分类目标、BN、Padding、模态有效性与原训练顺序。CC/MSCL/CSCL 系数 0.005/0.05/0.05。

Ranking 平均使用 Phase 2.4 已验证的五视图 eligible 监督对总数（含 hinge 为零的合格对）；分母为零时该项可微零。每个 Seed 两条件共享初始权重、训练输入、Difficulty 与每轮 Batch 顺序。后续 Teacher 的参数随各自训练轨迹更新。仅该 Ranking 变换构成实验因素。各条件须先通过真实 Smoke 与 checkpoint 恢复检查。两组新的 CMERC 运行均以 Validation W-F1 最早最大值选模。

报告逐 Seed、逐 Epoch 指标和全参数分项梯度统计。末段固定第 71–80 轮。以配对差异评估平均 W-F1 不低于原始 CMERC、平均 ECE15 低于原始 CMERC 与 M³Net、至少 2/3 Seed ECE15 改善、NLL 不恶化，并报告各 Seed 的 W-F1 退化幅度。三个 Seed 共享样本，统计描述性。明显 W-F1 退化的幅度与跨 Seed 一致性单独讨论，未设置事后硬阈值。

本地历史 TITAN Xp GPU0，PyTorch 1.13.1+cu117，最多两个并行训练进程。只使用 Train/Validation。Test、官方特征、学习率搜索、E2 及其他因素的训练均不属于本轮。私有 checkpoint 和数据留本地。不得覆盖历史产物。
