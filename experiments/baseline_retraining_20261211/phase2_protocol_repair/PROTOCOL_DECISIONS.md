# Phase 2 冻结协议与选择规则

本阶段只运行 Seed=20261203 的八个 Train/Validation Pilot：IEMOCAP 修正监督后的 M³Net/CMERC；MELD 的 legacy、CE、target-only focal 各运行两个模型。当前文档在查看 Pilot 结果前建立。

- 父提交 `b42cfce642178e350372451e2154ebf1274429f4`；独立分支 `baseline-retraining/phase2-protocol-repair-20261211`。
- 真实输入严格固定 IEMOCAP D 和 MELD MinMax B + COSMIC + DenseFace V0；只从十二个 LYX 重建 Train/Validation 分片读取数值，混合容器仅读取 ID、原始标签及冻结有效性元数据。禁止官方特征数值、Test、V3。
- 未知标签保留为 −1，完整保留其特征、位置、speaker 和上下文；原始 known-label mask 同时控制分类、CC、MSCL/CSCL 和 Train-only Difficulty。
- 保留发布源顺序、原 BN 与未 pack BiGRU、现有缺失交集规则、IEMOCAP 作者类权重；不更换或重提特征。
- Adam，固定 LR=1e-4、WD=3e-5、Batch16、FP32；IEMOCAP80轮/dropout0.5，MELD40轮/dropout0.4，图结构与CC/MSCL/CSCL系数不变。
- MELD legacy 逐项复现原 logp 调制/全类别目标；CE 为标准目标类别交叉熵；标准 focal 为 `−mean((1−p_y)^2.5 log(p_y))`。同一条件对两个模型使用相同分类目标。
- 所有模型独立初始化。每个 CMERC 条件使用对应新 M³Net 的 Validation 最佳 checkpoint 生成冻结 Train-only Difficulty；辅助视图仍使用期初 CMERC 自身冻结快照，不把 M³Net 当作每步辅助视图。
- 先完成八种配置的真实 Train/Validation Smoke、有限前后向和完整 checkpoint/Adam/RNG 恢复，再启动 Pilot。Smoke 权重不作为 Pilot 初始化。
- 每个 batch 记录 raw/scaled loss、全部可训练参数上的分项梯度 L2 范数、有效话语/视图数量、正负支持数。诊断复用同一计算图，不增加随机前向；记录完整私有日志，公开每轮聚合。
- 每个模型只按 Validation Weighted-F1 选择 checkpoint，完全同分取最早轮。Macro-F1、Accuracy、ECE15、多分类 NLL 仅作辅助诊断。
- **共同损失候选的预设排序：**对每种 MELD 损失，将 M³Net 与 CMERC 的最佳 Validation W-F1 等权平均，取均值最高者；完全同分时优先 CE，其次标准 focal，再 legacy。同时保留每个模型的独立排序和取舍，不能单凭单 Seed 宣称稳定增益。
- 原历史 Seed=20261203 的同组 Validation 分数只作历史参照；新 MELD legacy 为主要同期对照。IEMOCAP 改善归于监督政策修复后的整套运行，不声称已识别单一机制的因果占比。
- 复用并验证历史 PyTorch1.13.1+CUDA11.7环境，记录实际扩展/框架版本；源码和元数据以独立执行快照、Git commit、未提交 diff、SHA、静态依赖与实际导入模块共同冻结。
- 不做 LR 搜索、五 Seed 正式训练或 Test；不修改原工作区和历史结果。完成八个 Pilot 和交付后停止。

机器可读规则位于 `baseline_protocol_repair/protocol.json`。所有实际执行参数与源码锁再随每个 run 保存；输出为单 Seed Validation Pilot，不是最终性能声明。

## Smoke 恢复数值验收补充（Pilot 开始前）

首轮四个 Smoke 在逐字典浮点比较处被拒绝；四路 RNG、模型全部参数/buffers、分类决策及混淆矩阵严格一致，连续指标最大差为5.96e−8，详见 `SMOKE_REPLAY_DIAGNOSTIC.json`。仅 ECE、NLL 和 classification_batch_mean 使用绝对容差1e−6（相对容差0）；其他字段与状态继续严格相等。修复后创建新源码锁和独立私有目录，全部八组 Smoke 重新运行，首轮失败记录保留。本补充不更改目标、预算、特征、模型或选模规则。
