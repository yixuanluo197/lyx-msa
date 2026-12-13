# Phase 2.3：IEMOCAP CMERC 训练稳定性与梯度几何

基线为 `baseline-retraining/phase2-2-seed-meld-visual-20261211` 的 `1da984690a2e7e503c62fdd2bf8e1699793e9447`。诊断仅使用 IEMOCAP Train/Validation 的冻结来源、历史聚合记录和 Train batch。旧代码、数据、结果和权重只读。所有模型与梯度诊断在原本地 TITAN Xp 和 PyTorch 1.13.1+cu117 环境中执行。模型及训练状态只在内存中使用。

A 使用六个 Seed 的 Train-only Difficulty。报告全部 15 个无序 Seed 对的 Spearman（平均秩）和 Kendall tau-b，并按原课程和稳定排序规则计算第 1、20、40、80 轮对话集合的交集、Jaccard 和等规模重合率。秩和集合是不同对象。课程饱和时集合相同仍可伴随原始难度排序差异。

B 使用同一份签名 CMERC checkpoint、同一 Train batch、相同参数与 buffers 重放。分别比较 eval 重复、train 固定 RNG 重放和 train 连续 RNG。每个模式报告 logits、loss、全参数梯度的最大绝对差。记录活跃 Dropout 的证据及运行中的 CUDA index_add 路径。原设备默认算法用于主比较，确定性兼容性单独检查。数值差异的解释限定在实测环境、张量和重复次数。

C 对 20261203、20261205、20261207 重建原初始化、期初 Teacher、训练顺序和 RNG。每个 Seed 的上限为第 1 轮真实存在的前三批。原 15% 课程和 Batch16 在第 1 轮实际只产生 1 批，因此第 2、3 批无观测。逐分量求梯度，报告未加权与加权 L2、相对分类梯度比例、两两余弦、监督计数，检查加权和与原总损失梯度之差。反事实归一化使用五视图有效监督对之和作为分母，仅测量该批梯度。零范数的余弦记为不可估计。

六 Seed 的轨迹共享同一语料。三个首批梯度仅用于机制诊断，余弦为负也只说明该局部方向存在冲突，无法识别它对选中轮次、最终 W-F1 或 ECE 的因果影响。历史 MELD Dropout 实验和 XP CPU 梯度连通性检查直接引用。后续受控训练另立实验。

## 复核入口

从本仓库根目录使用历史 `cmerc-xp-repro` Python 运行。以下脚本路径相对于本实验目录，输出参数指向新的目录或文件。运行 GPU 诊断前绑定存档中的 GPU0 UUID，并保持冻结环境的库搜索路径和线程数。

| 入口 | 参数 |
|---|---|
| `audit.py` | `--output <new-aggregate-dir>` |
| `geometry.py` | 对 20261203、20261205、20261207 各运行 `--seed <seed> --private <new-private-dir>`，随后运行 `--aggregate --private <same-private-dir> --output <new-aggregate-dir>` |
| `rng_replay.py` | `--output <new-aggregate-json>`，默认历史 20261203 Phase 2 源码和最佳 Checkpoint |
| 单测 | `python -B -m pytest -q <phase2_3_cmerc_dynamics-directory>` |

B 的 eval 梯度补充探针使用局部关闭 cuDNN 的后端。原 PyTorch 1.13 cuDNN GRU 拒绝 eval backward，报告中原后端的该梯度字段保留为不可用。默认 eval 前向及两个 train RNG 条件继续使用原 cuDNN 路径。
