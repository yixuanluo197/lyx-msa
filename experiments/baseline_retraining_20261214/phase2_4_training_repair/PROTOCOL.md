# Phase 2.4 自建特征训练协议短程验证

基础分支 `baseline-retraining/phase2-3-cmerc-dynamics-20261214`，提交 `3c10601f6bb2a3cf7bb2b73401cb459f062d9a3c`。IEMOCAP 使用固定 D 自建特征，Canonical Train 5163 条（5112 条已知标签）、Validation 647 条（646 条计分）。保持原特征有效性、类别顺序、BN、未打包双向 GRU、Dropout=0.5、Batch16、FP32、Adam、LR=1e−4、WD=3e−5。训练前和 Validation 前按原规则重置同一 Seed。分别使用 20261203、20261205、20261207。Checkpoint 按 Validation W-F1 最大值选取，完全同分取最早轮次。

每个条件从对应 Seed 的原始初始化开始，训练预算固定 **10 轮**，覆盖 7 轮课程饱和及之后的训练。末段定义为第 8–10 轮。各条件先通过真实 Train/Validation Smoke、序列化恢复检查与来源绑定。对照也运行相同预算，避免拿 80 轮最优值当作 10 轮参照。

| 组 | 模型 | 条件 |
|---|---|---|
| 共同对照 | M³Net、CMERC | 原始执行路径 |
| A | M³Net、CMERC | 仅在文本 GRU 前向调用内部关闭 cuDNN，由该前向生成相应反传图，图算子继续用原路径 |
| B | CMERC | 原 Ranking 求和、按有效话语×视图对数平均、用历史中位对数恢复尺度后的平均 |
| C | CMERC | 原同 Seed Difficulty、冻结共享 Difficulty |

A 中每个 CMERC Seed 的课程仍取该 Seed 原签名 M³Net Difficulty。训练中的期初 Teacher 沿用原构造和更新机制，使用对应条件的 GRU 后端。固定模型重放中另测显式 Dropout、GRU 输出、梯度、成本和同操作数的 CUDA 累加误差。

B 中保持原系数 0.005、0.05、0.05。Ranking 平均分母计入五个视图所有合格监督对，包含 hinge 为零的合格对。零有效对时该项为可微零。尺度对照用参考量 **3733** 乘以平均 Ranking。3733 来自三个相同 Seed 的历史完整 Train 诊断，每个 Seed 80 轮、541 个 batch，共 1623 个 eligibility 计数的中位数。该量预先冻结，仅近似维持典型批次的梯度尺度。它不保证每一个批次梯度相等。原始收据 SHA-256 分别为 `ae147a5d1bb34e21e1f1fcd70a8299e554eed907a78d74254007f3d8785064ce`、`8e1fa40d58293ed48a858c722d6ae8e2428b4259221956aceacb6b6cf89d5f24`、`cff7af632d07098ff867550b35e8f89e40ceb29922198819bfebc1b06e43bc66`。

C 的三份原 Difficulty 只来自已冻结同 Seed M³Net 的 Train 预测。先对完整对话名单计算平均并列秩，再跨三个 Seed 等权平均，平均秩并列按原 Canonical 次序。每轮按原比例选前缀，再恢复原 Canonical 遍历顺序和原 Batch16 规则。因难度实验改变早期成员，前六轮具体批次内容和形状可变。两条件从相同权重、期初 Teacher 和 RNG 规则开始，后续 Teacher 是各自训练轨迹的结果。第 7 轮起两条件对话集合及顺序一致。

只做单因素比较。主要比较同 Seed 最佳 W-F1 Checkpoint 的 W-F1、ECE15、NLL，辅助报告 Accuracy、Macro-F1、多类 Brier、末段与运行成本。候选进入下一轮需 W-F1 平均不降，同时 ECE15 和 NLL 平均改善，并检查逐 Seed 是否一致。三个 Seed 共享样本，统计仅作描述。短程试验不用于宣称最终性能。

MELD 只复核现有三 Seed Legacy、自建 MinMax B/COSMIC/DenseFace V0 和 XP04 历史 Validation 的可比范围。测试集、特征提取、扰动、E2、全量训练与学习率搜索均不属于本阶段。
