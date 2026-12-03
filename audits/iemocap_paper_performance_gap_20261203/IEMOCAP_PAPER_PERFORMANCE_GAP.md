# IEMOCAP 原论文性能差距专项诊断

**结论。** 当前最值得优先控制的特征变量是视觉。V2 使用为 IEMOCAP 重建的 Conv3D C100，CMERC 发布训练使用历史 DenseFace 342 维缓存。在相同 Canonical 话语、六类标签、视觉共同覆盖和固定 Ridge 参数下，只换入发布视觉，三模态 Validation W-F1 从 51.97% 升至 58.43%。这个结果建立了特征层面的差异。它无法解释全部 11–13 个百分点，也不是对完整 M³Net 的重训测量。公开脚本的训练池和选模行为、未公开的作者实际验证清单，以及当前实现的 Padding 和课程遍历差异同时限制跨报告归因。 [特征替换实测](IEMOCAP_REFERENCE_FEATURE_SWAP_VALIDATION.csv) · [实现审计](M3NET_IMPLEMENTATION_AUDIT.md)

## 历史差距

| 方法 | CMERC Table 4 Test W-F1 | LYX V2 已锁定 Test W-F1，三 Seed | 差距 |
|---|---:|---:|---:|
| M³Net | 69.61% | 58.369% ± 1.820 | 11.241 个百分点 |
| CMERC | 71.98% | 59.100% ± 1.831 | 12.880 个百分点 |
| CMERC 相对 M³Net | +2.37 个百分点 | +0.731 ± 1.822 个百分点 | 1.639 个百分点 |

上表只引用先前已锁定的汇总。此次新计算使用 IEMOCAP Canonical Train 和 Validation。未读取 V2 Test 分片、原始 Test 标注或逐话语 Test 结果，未用 Test 选配置。发布的参考 pickle 是同包封装，两份受签名校验后在诊断中只按 Train／Validation ID 查询。所有 M³Net 与 CMERC 权重仅加载检查，未执行优化器步。 [Table 4](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5) · [LYX 历史汇总](../../downstream_v2/FINAL_BASELINE_COMPARISON.md#iemocap)

## 特征：三种证据

- **视觉。** C100 是原生 128×5³ Conv3D、IEMOCAP 六类训练、目标脸和头肩上下文。CMERC 发布模型输入是与 MMGCN 共源的 DenseFace 342。M³Net 附录确实描述 IEMOCAP 3D-CNN，发布脚本实际选择 DenseFace；其 `3DCNN:512` 只是另一维度键。CMN 式 100、历史 512 和 DenseFace 342 是三套不同来源的接口。V2 Train／Validation 视觉有效 4,845／592 行，发布缓存全零 19／2 行。共同视觉观测为 4,837／590 行。发布视觉在相同覆盖下仍改善固定探针，覆盖率无法单独解释此结果。 [M³Net 补充材料](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) · [特征审计](FEATURE_RECONSTRUCTION_DIFFERENCE.csv) · [对齐收据](DATA_ID_AND_LABEL_RECEIPT.json)
- **文本。** 两路均由公开 Meta RoBERTa-Large 初始化，沿用 COSMIC 最后四层 BOS 各 1024 维、顺序 −1 至 −4。LYX 使用自己的任务微调权重，原始 COSMIC checkpoint 未恢复。V2 提取存储四层，平均发生在下游逐层归一化之后。论文写 LayerNorm，作者公开命令选择四组 BN，V2 同样用 BN。V2 M³Net 的 BN 排除 padding、变长文本走 packed 双向 GRU；当前 CMERC 对全有效的真实文本仍使用原 padded 路径。固定三个 M³Net 权重仅恢复 padded 推理，W-F1 平均 −0.105 个百分点；训练期 BN 统计的影响仍需独立测量。 [COSMIC 提取代码](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) · [特征审计](FEATURE_RECONSTRUCTION_DIFFERENCE.csv)
- **音频。** V2 使用带字段哈希的标准 IS10 1582 维，CMERC 发布代码也按 IS10 1582 消费，M³Net 附录写 IS13。历史 OpenSMILE 版本、列名及前处理未获验证。V2 全量发布分片与此前标准 IS10 smoke 的同一 103 条 Train／Validation 话语位相同，这 103 条与发布缓存没有逐向量精确匹配。全量逐列核对则显示同索引 Pearson 中位数 Train 为 0.999972、Validation 为 0.995828。仅在 Train 拟合一对一列匹配，1582 列全部返回同索引。两种结果可以同时成立：诸列的行间变化高度对应，逐话语向量原幅值仍不同。固定 Train 标准化探针中，两份音频单独表现接近，只换发布音频对三模态 W-F1 改变约 −0.03 个百分点。正式 M³Net 的音频线性层直接读取原幅值，这个探针未测量尺度对正式优化过程的影响。 [特征审计](FEATURE_RECONSTRUCTION_DIFFERENCE.csv) · [对齐收据](DATA_ID_AND_LABEL_RECEIPT.json)

## 划分、标签和时序

- 利用原划分审计的逐 ID 证明，固定 Train 108 对话／5,163 行与 Validation 12／647 行相加正好是原始 120／5,810 的训练池。训练池为 Session 1–4。31 个 Session 5 Test 对话的成员与原发布一致。V2 保留 RoBERTa 清单的 Test 顺序。论文说训练池留出 10%，作者实际验证 ID 为 **UNKNOWN**。发布 `train_cm.py` 和基线入口传 `valid=0.0`，其训练 loader 也未绑定计算出的 train sampler，公开代码会在训练中跟踪 Test。论文实际运行是否采用那份脚本的选模行为仍无记录。本轮没有更改划分。 [原始划分审计](../cmerc_original_paper_split_20261128/ORIGINAL_PAPER_SPLIT_AUDIT.md) · [固定协议](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)
- 六类顺序 `hap, sad, neu, ang, exc, fru` 一致。按同一 ID 对齐，V2 5,758 条已知 Train／Validation 标签全部等于发布整数标签。52 条 `xxx` 为 Train 51、Validation 1，官方缓存均是类 0（`hap`），旧缓存标签生成过程未知。V2 保留其特征、时间位置和说话人，仅屏蔽监督。该差异集中在少数类 `hap`，不能用两边的总样本数相同掩盖。 [对齐收据](DATA_ID_AND_LABEL_RECEIPT.json) · [原始标签解析](../../extractor_reconstruction/prepare_inputs.py)
- 按 ID 对齐后，全部 5,810 条的 M/F one-hot 均相同。`qmask[T,B,2]` 在真实行 one-hot，`umask[B,T]` 标记真实序列前缀，`modality_valid` 独立于目标掩码。V2 按真实开始秒排序，同起点保留原次序；与官方缓存顺序相比，Train 有 46 个对话的 176 个位置移动，Validation 有 5 个对话的 28 个位置移动，未增删话语。参考特征探针先按话语 ID 映射到 V2 顺序。Ridge 只看单话语，因此此试验不衡量历史顺序对 GRU 的影响。 [时间排序](../../extractor_reconstruction/prepare_inputs.py) · [对齐收据](DATA_ID_AND_LABEL_RECEIPT.json)
- 冻结权重实验显示，缺失视觉零向量被当作有效会产生非零视觉表示，并改变有真实视觉邻居的预测。固定 V2 权重，仅切换零槽观察状态的 W-F1 三 Seed 变化为 −0.435、+0.860、−0.315 个百分点。原图算子和 V2 图重写在固定投影与全观察条件下最大 log-prob 差为 2.10×10⁻⁵。没有证据显示这两项中的任何一项独自造成两位数落差。 [模型与掩码实测](M3NET_IMPLEMENTATION_AUDIT.md)

## 七组 Validation 诊断

每组覆盖同 12 个对话的 646 条已知标签，含 54 条无视觉的已知话语。冻结 M³Net 在三个最佳权重上屏蔽对应模态的观测位和图边，保留全部时间位置，并对照完整模态分数与锁定收据一致。该反事实测的是已训练网络对输入的依赖。独立 Ridge 只在 Train 已知样本拟合，每个模态在有效 Train 行估计标准化，按宽度开方缩放，无效块置零，固定 `alpha=1`，文本四层平均，七组共享全部设置。该探针测的是冻结表示的线性可分性。 [消融 CSV](IEMOCAP_MODALITY_ABLATION_VALIDATION.csv) · [诊断代码](diagnostic_ablation.py)

| 使用模态 | 冻结 M³Net W-F1 / Macro-F1 | Train-only Ridge W-F1 / Macro-F1 |
|---|---:|---:|
| Text | 43.88 / 48.08 | 51.43 / 47.95 |
| Audio | 21.69 / 19.44 | 38.72 / 36.32 |
| Visual | 15.65 / 14.44 | 29.13 / 26.67 |
| Text + Audio | 56.97 / 56.23 | 57.78 / 55.71 |
| Text + Visual | 46.42 / 47.84 | 49.92 / 46.08 |
| Audio + Visual | 20.76 / 19.61 | 38.45 / 36.46 |
| Text + Audio + Visual | 57.54 / 56.27 | 51.83 / 48.58 |

冻结网络保留文本和音频即可达到完整 W-F1 的 0.57 个百分点以内。单模态视觉最弱，当前视觉给文本＋音频的边际收益很小。为区分“模态通常较弱”和“V2 替代表示较弱”，另作五种来源组合的探针。两边都使用同一共同视觉掩码、同一 Train 标签和同一 Validation 评分行。

| 三模态探针特征来源 | Validation W-F1 | Macro-F1 | W-F1 相对全 V2 |
|---|---:|---:|---:|
| 全 V2 | 51.97% | 48.74% | — |
| 仅替换发布文本 | 52.41% | 49.37% | +0.44 |
| 仅替换发布音频 | 51.94% | 48.59% | −0.03 |
| 仅替换发布视觉 | 58.43% | 56.42% | +6.46 |
| 全发布特征 | 57.47% | 55.33% | +5.50 |

发布 DenseFace 单模态较同掩码 C100 提高 2.58 个百分点，三模态替换提高 6.46。这给视觉优先级提供了直接证据。线性探针未复现论文模型、特征生成器或原始训练轨迹，+6.46 无法折算成论文差距的份额。发布 COSMIC 权重的实际拟合身份也不能从缓存反推。 [固定来源替换结果](IEMOCAP_REFERENCE_FEATURE_SWAP_VALIDATION.csv) · [替换代码](reference_feature_probe.py)

## CMERC 增益的解释边界

三个种子的 Validation W-F1 差分别为 +2.113、−0.005、+0.065 个百分点，平均 +0.724，主要由第一个 Seed 贡献。Test 历史配对差的样本标准差为 1.822 个百分点。实测 324 条 Train 难度与归档一致，240 轮的课程和损失收据均通过核验。最佳权重 Train 快照中，CC 的加权梯度约为分类 NLL 的 9.1–15.3 倍，两路 HSCL 均有有限非零梯度。CC 与 NLL 的梯度夹角余弦为正。恢复发布源码的动态填充分母会改变五路中模态移除视图的预测，V2 的实际课程也有批次重排。上述差异可能与较小增益有关，当前证据无法分摊各自的影响。 [CMERC 损失诊断](CMERC_LOSS_DIAGNOSTIC.md)
