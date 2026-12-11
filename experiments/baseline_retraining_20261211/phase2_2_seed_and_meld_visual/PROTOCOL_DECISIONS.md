# Phase 2.2 运行前决策

父分支phase2-seed-confirmation-20261211，提交1382081727310ca3bdc1f9d9e6423a09c8c14846。新分支phase2-2-seed-meld-visual-20261211，历史代码、特征和结果不覆盖。

## IEMOCAP

复用1475/20261203/20261204，新增20261205/06/07各自M³Net与CMERC。全部采用Phase2.1修复的Weighted NLL、D全重建输入及原训练配置；LR=1e-4、Adam、WD3e-5、Batch16、FP32、80轮，BN/未pack BiGRU/Dropout/课程比例/CC-MSCL-CSCL系数/Validation W-F1选模及最早同分均不变。每个CMERC绑定自身Seed新M³Net的Train-only Difficulty，独立初始化。

新增6项先通过真实Smoke，再完成480轮训练；既有6模型480轮仅复用。六Seed报告每个模型W-F1、Macro-F1、Accuracy、ECE15、多类Brier、NLL的均值、样本SD(ddof=1)、中位数，逐SeedCMERC−M³Net差及留一Seed敏感性。Brier严格沿用仓库多类求和定义；从既有Validation预测缓存及签名Canonical已知标签按样本键配对补算，不重前向。来源核验发现旧selection未单独签名预测缓存，因此本轮登记缓存首次使用SHA，要求Canonical样本键、known mask、分类指标和混淆矩阵完全重放，ECE/NLL绝对差≤1e−6；不能声称旧缓存已有独立历史签名。

20261203不得因ECE差而排除。客观故障只包括可证实的来源/参数/数据mask错误、非有限优化、未完成预算、损坏或错误选模checkpoint等；性能尾部、过置信或不同选中轮次本身不是故障。留一Seed结果只描述敏感性，不据其事后重定义主均值。若无故障保留全部六Seed。Seed共享Dialogue，不宣称独立样本显著性。

## MELD V4

固定COSMIC文本与MinMax B音频特征、冻结DenseFace342编码器；保留YuNet和已有检测结果，不新跑检测器。七项视觉消融使用共同冻结检测/轨迹池，旧V0原生结果另作历史参考，避免把8fps/25fps前端变化或V0回填构造当作融合增益。原ASD评分只在轨迹/视频/权重签名一致时复用；固定框解码与DenseFace新编码写独立缓存。

身份模板扩充仅来自Train中有真实审核证据的身份样本。无人审时不把ASD一致、旧接受或机器相似度当审核；目标与第二候选margin及强竞争身份冲突保持显式约束。时间同步改进包括秒单位滞后、镜头内匹配、静音/低变化拒绝，不能只降低门限追求覆盖。研究MELD-FAIR的ASR/CTC，本地可运行则真实对照，不能运行的组件明确列缺依赖/权重。

90%为努力目标，匹配质量优先。技术接受与人工正确严格分列；没有人工分母时身份/说话准确率、正确新增率、误接受率标记不可估计。分层盲审包包括接受/拒绝、身份歧义、音画不同步和无稳定轨迹，媒体、脸图和身份向量留私有。无人审的候选保持PENDING_HUMAN_REVIEW。

全程Train/Validation，不读取Test标签、不用Test定阈值，不训练MELD下游模型、不改模型结构、不搜索学习率。视觉改进预先按Dialogue隔离开发/确认，不用情绪标签或最终覆盖反复调门限。所有候选源、参数、执行和缓存签名保留；结束后停止。
