# IEMOCAP 改善：CMERC 自建特征下的分类与校准问题

## 研究背景

目标是在 LYX 自建 D 特征（COSMIC 文本、IS10 音频、DenseFace V0 视觉）上保持或提升 M³Net 的分类性能，并检验 CMERC 是否能在相近的 W-F1 下稳定改善 ECE15、NLL 和多类 Brier。M³Net 和 CMERC 共享推理 backbone，CMERC 通过 CC、MSCL、CSCL 和 Curriculum 改变训练目标及轨迹，没有性能必然优于基础模型的数学保证。

## 已有实测结果

以下历史 Test 指标仅作已披露历史背景；目前新实验按 Validation W-F1 最早最大值选模。

| 实验与评价集合 | M³Net W-F1 % | CMERC W-F1 % | M³Net ECE15 % | CMERC ECE15 % |
|---|---:|---:|---:|---:|
| XP04 官方特征五 Seed，历史 Test | 68.30 | 68.37 | 14.77 | 6.72 |
| 自建 D 五 Seed，监督修复前 Validation | 68.95 | 67.96 | 10.62 | 9.17 |
| 上述同一批 checkpoint，历史 Test | 66.60 | 66.00 | 12.38 | 13.35 |
| Phase 2.2 修复监督后六 Seed，Validation | 70.55 | 68.96 | 8.31 | 10.10 |
| Phase 2.5 三 Seed，原 Ranking SUM | 69.29 | 66.78 | 7.21 | 9.28 |
| Phase 2.5 三 Seed，Ranking MEAN | 69.29 | 68.64 | 7.21 | 9.34 |
| Phase 2.7 XP04 五 Training Seed，原 SUM Validation | 71.74 | 69.07 | 9.73 | 9.33 |

来源：[XP04](experiment_records/04_xp_mainline_validation/reports/XP_MAINLINE_REPRODUCTION.md)、[自建 Validation](audio_visual_reconstruction/AUDIO_VISUAL_VALIDATION_ABLATION.csv)、[历史 Test 聚合](audio_visual_reconstruction/AUDIO_VISUAL_TEST_COMPARISON.csv)、[Phase 2.2](experiments/baseline_retraining_20261211/phase2_2_seed_and_meld_visual/IEMOCAP_PER_SEED_RESULTS.csv)、[Phase 2.5](experiments/baseline_retraining_20261214/phase2_5_iemocap_ranking_confirmation/FINAL_REPORT.md)、[Phase 2.7](experiments/baseline_retraining_20261220/phase2_7_xp_seed_confirmation/FINAL_REPORT.md)。

Phase 2.5 Ranking 平均显著降低加权 Ranking 投影份额（90.42% → 0.29%），三 Seed W-F1 均提高，Brier 均下降，但 ECE 仅 1/3 改善，平均 ECE 微升。Phase 2.6 的固定 2e-4 和 Cosine 均使 CMERC MEAN 在三个 Seed 上 W-F1 下降，平均 ECE/NLL/Brier 恶化；固定 1e-4 保留对照。[Phase 2.6](experiments/baseline_retraining_20261220/phase2_6_iemocap_lr_strategy/FINAL_REPORT.md)

XP04 五个 Training Seed 为 42、1475、2024、3407、67137。Phase 2.7 全部报告，仅 1475 和 67137 的 CMERC ECE 优于 M³Net。67137 ECE 由 13.97% 降至 4.46%，W-F1 同时下降 5.16 个百分点。选择单一有利 Seed 会造成选择偏差。全五 Seed ECE 均值降低 0.41 个百分点，NLL/Brier 均值仍恶化，不能宣称稳定校准优势。

## XP04 与当前划分和实现

XP04 IEMOCAP 在原 120 个训练 Dialogue 中，以固定 split_seed=1475 随机留出 12 个验证 Dialogue，共用同一划分。原论文实际 12 个 ID 未公开，当前 Canonical 则固定采用官方发布 RoBERTa 特征文件的有序 Train/Validation ID。12 个验证 Dialogue 仅 1 个与 XP04 重合。Test 同为 Session 5 的31个 Dialogue。MELD 均使用官方 Dev。当前 Canonical Session 1–4 Train/Validation 归属如下。

| Session | Train Dialogue | Validation Dialogue |
|---|---:|---:|
| 1 | 26 | 2 |
| 2 | 27 | 3 |
| 3 | 27 | 5 |
| 4 | 28 | 2 |

IEMOCAP 现有 Validation 来自 Train 已出现的 Session；Test 是独立 Session，可能有说话人及声学、表情等分布变化。当前 Validation 仅12个 Dialogue，MELD 为114。历史同一批 IEMOCAP Checkpoint，CMERC 从 Validation 到 Test 平均 ECE 升4.18个点，M³Net 升1.76个点。MELD MinMax B + V0 历史 Test ECE M³Net 21.41%、CMERC 14.26%，五 Seed 全改善；IEMOCAP 历史 D Test 仅2/5改善。两库训练预算、损失（IEM class-weighted NLL vs MELD Legacy Focal）、辅助权重及课程速度也不同，不能仅凭数据集规模解释因果。[划分](canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [MELD 历史报告](meld_minmax_final/MELD_MINMAX_FINAL_TEST_REPORT.md)

XP04 continuous RNG、ATen GRU、capacity-safe 随机 Batch、作者外部 Difficulty、原图运算与当前每轮重置 RNG、cuDNN、发布顺序、同 Seed Train-only Difficulty、显式缺失模态路径存在差异。历史单 Seed 1475 官方特征 Batch 组织实验，固定 source_order 后 CMERC Test ECE 由3.98%升至15.75%，W-F1 约保持；跨 GPU 与数值非确定性限制严格因果。当前已修复51条 IEMOCAP Train 原始未知标签错误监督；不恢复该问题。该历史证据支持训练协议敏感性，尚未定位单一根因。[历史 Batch 消融](experiments/minimal_ablation_validation/20261023T043115Z/reports/CMERC_MINIMAL_ABLATION_RESULTS.md) · [Phase 2.4](experiments/baseline_retraining_20261214/phase2_4_training_repair/FINAL_REPORT.md)

## 视觉特征与校准

历史四组自建文本条件下，三共同 Seed 的 Validation ECE（M³Net / CMERC）为：官方 A/V 12.65/10.19%；自建音频+官方视觉 12.41/8.47%；官方音频+自建视觉 8.69/11.16%；自建 A/V 9.76/11.02%。完整五 Seed 的视觉替换方向不一致，所观察反转不能归因于视觉质量本身。既有 D 特征的音视频有效性与辅助移除方案会改变有效监督对，视觉选择可能是影响因素，但需要独立受控验证。Phase2.5 三 Seed CMERC MEAN 错误预测平均置信度均高于对应 M³Net，表明过度置信有实际证据；其原因仍待分离。

## 下一步已授权实验：Leave-One-Session-Out

在 Session 1–4 内做四折（留出一个 Session 作为 Validation，其他三个 Train），保持 Session 5 封存。目的为检测下游跨 Session 校准表现、Session 依赖性与 Seed 波动；与视觉替换机制实验分别研究。每折三固定 Seed 20261203/05/07，M³Net 和 CMERC 原 SUM 各80轮，固定1e-4，其余协议与 Phase2.2 对齐。所有 fold 内配对比较 W-F1/ECE15/NLL/Brier，按 Validation W-F1 选模。实验中重新生成对应 fold/Seed 的 Train-only Difficulty。

**方法边界**：冻结 COSMIC 曾由原 Canonical Train 标签微调、原 Validation 选模，IS10 z-score 也在原 Train 拟合。重新划分时多数 held-out Session 话语曾参与上游拟合，故本次仅为冻结特征条件下的下游跨 Session 诊断，不能宣称全流程未见说话人。严格全流程独立验证须另外进行逐 fold 特征拟合。本轮不读取或评价 Session5。详见 [Phase 2.8 协议](experiments/baseline_retraining_20261220/phase2_8_iemocap_loso/PROTOCOL.md)。

## Phase 2.8 实验完成

四折×三 Seed×双模型共24个完整80轮运行全部完成。按 Session 与 Seed 等权平均，M³Net/CMERC W-F1 为62.64%/63.07%，ECE15 为13.83%/15.04%，NLL 为1.097/1.070，Brier 为0.535/0.534。CMERC 在12对中8对 W-F1 改善、6对 ECE15 改善，四折均值仅 Session 2 的 ECE15 改善。末十轮 CMERC 在三折的平均 ECE15 更低，需结合训练轨迹和选模规则进一步研究。当前冻结特征包含上游监督暴露，故仅从下游角度评价 Session 划分敏感性。[完整实验报告](experiments/baseline_retraining_20261220/phase2_8_iemocap_loso/FINAL_REPORT.md) · [逐 Seed 及 Fold](experiments/baseline_retraining_20261220/phase2_8_iemocap_loso/PER_SEED_METRICS.csv)。
