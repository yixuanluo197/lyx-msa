# MELD 音频最终冻结决策

**正式冻结 MinMax B，供后续原始音频 Clean/Corrupted 配对实验使用。** 归一化方案在 Test 开封前由五 Seed Validation 结果决定。Test 特征、全部锁定权重及前向通过完整性核验，Test 分数仅用于最终评价。

| 冻结资产 | SHA-256 |
| --- | --- |
| 1,611 维 L2 坐标与顺序 | `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9` |
| Canonical Train 拟合 MinMax | `4afa7534387277b5505005ef06d3050e5ec260befbf8c10e62f5a5c2a9de7ae5` |
| 配套单层双向 BiGRU | `cd19000ab160405221dfed18ffc94931808f80b9dfaba44b4e214f1271f188d1` |
| Test 权重及特征评价锁 | `2767c439f47881607b21c9ed680ba39550b72c074b686a767ee124de7b86e26f` |

Clean 与 Corrupted 共用冻结 FFmpeg、openSMILE IS13 ComParE、L2 坐标、MinMax、BiGRU 和固定 33 步上下文。MinMax 沿用 Train 极值，保留任何越界值。改变一条输入音频时，将同一 Dialogue 的音频按数值 Utterance ID 排序并重新计算完整的双向上下文，输出按原始键回填。缺失位置保留，对应的模态有效性掩码与监督掩码独立。

StandardScaler 历史资产各自保留。MinMax 与配套 BiGRU 属于 LYX 重建，原作者的实际缩放步骤仍未确认。
[Validation 决策](../meld_scaler_ablation/MELD_SCALER_ABLATION_FINAL_DECISION.md) · [Test 报告](MELD_MINMAX_FINAL_TEST_REPORT.md) · [冻结与评估摘要](MELD_AUDIO_FINAL_SHA256.json)
