# Phase 2.7 XP04 Training Seed 确认（IEMOCAP）

固定全部 XP04 五个 Training Seed 42、1475、2024、3407、67137，复用 Phase 2.1/2.2 的已签名 1475 同模型配对，新增其余四个 Seed 各 M³Net 和 CMERC 80 Epoch，共八次新训练。目的是在当前自建 D 特征、固定 Canonical 划分下检验原 XP04 Seed 集合是否带来稳定的 CMERC ECE15 优势。比较基准为 Phase 2.2 原始 Ranking SUM 训练协议；Phase 2.5/2.6 的 Ranking MEAN 是独立研究候选，本次只执行原始 SUM（0.005），以隔离训练 Seed 集合。每个 Seed 的 CMERC 使用同 Seed M³Net 已选 checkpoint 生成的冻结 Train-only Difficulty。保持种子固定后的初始化、训练和验证 RNG 策略。

IEMOCAP Canonical Train 108 Dialogue、5163 条上下文（5112 已知标签）；Validation 12 Dialogue、647 条（646 已知计分）。严格沿用已修复的 known-label 监督、发布顺序、D 自建特征、原 cuDNN GRU 和 BN、原课程、Adam LR1e-4、WD3e-5、Batch16、FP32、Dropout0.5、MSCL/CSCL 0.05，Validation W-F1 最早最大值选模。新运行每轮记录 W-F1、Macro-F1、Accuracy、ECE15、NLL、多类 Brier、训练及 Validation 损失（历史1475若每轮Brier缺测保持空值，选中 Brier 从已签名聚合复用）。真实 Smoke 和来源检查后训练，保存相同 Seed M3/CM 的训练收据、Difficulty、选中 checkpoint 与实际设备。所有私有数据和权重保留本地。

本轮全部五 Seed 进入主表，按同 Seed 配对报告 ECE/NLL/Brier/W-F1 均值和样本标准差、改善 Seed 数及每个差值，并比较 Phase 2.2 六 Seed。XP04 历史公开聚合 Test 指标只作历史背景，当前主分析为 Validation。五 Seed 共享 Dialogue，描述性统计。绝不依据某个表现较好的 Seed 重新选择集合。仅 Train/Validation，不读取 Test 标签或预测、不执行 Test 前向。无额外训练策略搜索。历史结果不覆盖。沿用本地同型号 TITAN Xp 与历史环境（PyTorch1.13.1+cu117），按 Seed 固定设备并记录 GPU UUID。
