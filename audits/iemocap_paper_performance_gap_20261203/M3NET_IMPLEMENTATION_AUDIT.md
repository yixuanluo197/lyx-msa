# IEMOCAP M³Net 实现与输入审计

LYX V2 继承了公开 M³Net 的 GRU、说话人嵌入、低频超图、高频图和 `concat_DHT` 分类主干。V2 的 IEMOCAP 视觉投影、Padding 处理、缺失节点传播、训练遍历与选模协议有明确差异。官方 `Model` 的源文件在 M³Net `4d0fa88`、CMERC `815c7c0` 与 LYX `28e868e` 中拥有相同 Git blob `3e1b89bd6a9d100ab21ede5a3a879ff2c8ab6845`。V2 实际前向由 `MaskedM3Net` 调用这些层和掩码图算子。三个 IEMOCAP M³Net 正式运行的有效配置及逐轮日志与此版本对照。 [M³Net 发布训练参数](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md#L29-L35) · [CMERC 的 M³Net 基线参数](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L28-L37) · [V2 适配器](../../downstream_v2/m3net_adapter.py) · [正式产物索引](../../downstream_v2/DOWNSTREAM_ARTIFACT_SHA256.json)

## 逐模块核对

| 项目 | 官方 IEMOCAP 生效配置 | LYX V2 实际配置 | 差异与影响 |
|---|---|---|---|
| GRU | 四路 1024 维文本各自 BN 后等权平均，线性 1024→512，再经两层双向 GRU，每方向 256。音频和视觉只线性投影，`av_using_lstm=False`。 | 层数、宽度、方向、参数和模态职责一致；文本 BN 仅收集观察行，变长对话使用 packed GRU。 | 训练时官方 BN 的总体包含填充行，官方双向 GRU 还处理投影后的尾部填充。V2 排除这两项，因而短对话的有效文本表示和训练统计量可改变。 |
| Speaker Embedding | `use_speaker=True`，2×512；平坦化后取 `qmask.argmax`，仅加至文本节点。`use_modal=False`，位置嵌入禁用。 | 同上，`qmask` 对真实话语仍是原 M/F one-hot。 | 当前 IEMOCAP 的文本全部有效，嵌入的作用范围保持。 |
| Hypergraph | 共享 `fc1(512,512)`，3 层低频 `HypergraphConv`，学习 1,000 个超边权重和 5,200 个位置权重，按发布公式计算节点与超边度，聚合后加偏置和 LeakyReLU。 | 保留参数、索引和归一化公式，使用张量 `index_add` 替代 PyG 聚合；屏蔽缺失节点的两次 incidence 及偏置，按有效节点重算度。 | 观察完整时两实现的数值接近。缺失时，剩余视觉邻居和跨模态组的归一化会改变。 |
| Multi-frequency Graph | 低频和高频各从同一图投影开始；高频做 4 层，`tanh(Linear([target,source]))`、对称度归一化，每层 `x←x+message`。 | 沿用门控参数，将线性权重按 target/source 分解为两个标量投影，分块乘法复原同模态时间边和同话语跨模态边；缺失端点被排除。 | 原高频权重及残差保留。观测掩码同时改变邻居集合和归一化。 |
| Graph Construction | 发布命令 `hyper/direct`。有效路径使用整段对话的同模态超边与同话语三模态超边。高频使用对话内同模态有向完全图和同话语异模态有向边；显式自环关闭。`windowp=windowf=10` 属于其他图路径。 | 相同对话和同话语关系，缺失模态节点不发出或接收消息；不会因未知标签移除真实话语。 | 这是有意的缺失模态语义。`direct` 不能解读成此分支使用 ±10 窗口。 |
| Fusion | `avl` 配合 `concat_DHT`，实际顺序为文本、音频、视觉；每个模态拼接低频／高频，`use_residue=False`，3072→6 分类。 | 相同次序、宽度、分类头及 Dropout→ReLU→分类。音频输入 1582 未变，视觉从 DenseFace 342 改为 C100，线性投影由 342→512 改为 100→512。无效视觉融合块为零。 | 视觉表示空间和 `linear_v` 可学习权重张量不同，投影少 123,904 个权重。固定输出维度 512 不构成特征等价。 |
| Attention | CLI 默认 `nodal_attention=True`、`attention=general`，但活跃的 `hyper` 分支未调用 MatchingAttention；`HypergraphConv` 在构造时用 `use_attention=False`。高频保留原可学习 `tanh` 边门控。 | 相同有效路径，保留原高频门控。 | 无额外注意力或缺失模态学习门控。 |
| Dropout | 0.5，GRU 层间及图输出分类前。 | 0.5，位置一致。 | 由于 packed GRU、不同 batch 顺序和 Seed，随机掩码轨迹可以不同。 |
| Loss | 官方图分支对所有打包标签计算类权 NLL。类先验顺序为 `(.086747,.144406,.227883,.160585,.127711,.252668)`，类权取倒数。 | 同样的 `log_softmax` 与倒数类权 NLL，只对 `label_mask & umask` 真值求均值。 | 在同一有标签行集上等价。V2 不把未知目标映射至其他类，也不移除其上下文槽。 |
| Optimizer | `torch.optim.Adam(model.parameters())`。 | `torch.optim.Adam(model.parameters())`，同 PyTorch 参数默认语义。 | 无已发现的优化器族差异。 |
| Learning Rate | `0.0001`。 | 固定 `0.0001`。 | 同值。 |
| Weight Decay | `--l2=0.00003`，作为 Adam 的 `weight_decay`。 | `weight_decay=0.00003`。 | 同值。 |
| Epoch | 80。 | 三个正式 Seed 均为 80 轮，每轮 7 个 Train batch。 | 轮数一致，实际训练话语和更新次数受划分影响。公开运行用完整 120 个对话时每轮有 8 个 batch。 |
| Batch Size | 16 个 Dialogue，IEMOCAP 的 train loader 未安装随机训练 sampler，按发布的 Dialogue 顺序。 | 同样最多 16，附加 952 条话语容量；对话间按 Seed 与 epoch 置换，对话内顺序保留。12 个 Validation 对话组成一个 batch。 | 正式日志均为每轮 7 个 Train batch。图的可学习边权按 batch 内槽位索引，共享语义相同，训练中的槽位暴露顺序不同。 |

官方代码出处包括 [投影与 GRU](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model.py#L614-L632)、[BN/LN 与平均](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model.py#L720-L744)、[低高频和图结构](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model_hyper.py#L127-L310)、[超图归一化](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/HypergraphConv.py#L120-L160)、[高频门控](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/high_fre_conv.py#L5-L36)、[维度配置](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L336-L410) 与 [损失和优化器](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L440-L463)。V2 对应实现见 [图算子](../../downstream_v2/cmerc_graph.py)、[训练与选模](../../downstream_v2/run.py)、[损失](../../downstream_v2/objectives.py) 与 [固定协议](../../downstream_v2/protocol.json)。

## 划分、顺序和监督

- Canonical 108 Train 与 12 Validation 互斥，合并与发布的 120 个训练池 Dialogue 同成员。Canonical 31 Test ID 与原始发布成员相同，顺序采用 RoBERTa 清单，和 raw `testVid` 的顺序不同。论文声明在训练池留出 10%，实际作者 Validation ID 仍未知。公开 M³Net 基线和 CMERC `train_cm.py` 的 IEMOCAP loader 入口传 `valid=0.0`，且 train loader 未接入其计算的 train sampler。公开训练循环记录每轮 Test 分数并取最大；目前没有证据将该公开脚本的选模行为等同于 Table 4 的作者实际运行。V2 的三个 Seed 使用同一固定划分与 Validation W-F1 最早峰值选模。 [逐 ID 审计](../cmerc_original_paper_split_20261128/IEMOCAP_DIALOGUE_SPLIT_COMPARISON.csv) · [官方 M³Net loader](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L65-L89) · [官方 M³Net 训练循环](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L467-L509) · [官方 CMERC 训练循环](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L744-L773)
- 两边的 IEMOCAP 六类索引均为 `hap, sad, neu, ang, exc, fru`；`hap` 和 `exc` 是独立类。官方 loader 直接提供 pickle 的整数标签。V2 原始标注只允许这六类，Train 有 51 条、Validation 有 1 条未知，处理为 `labels=-1` 且 `label_mask=false`，有效监督分别为 5,112／646 条。数字与本次签名分片实读一致。按 ID 检查，全部 5,758 条 V2 已知 Train／Validation 标签与历史缓存相同；52 条原始 `xxx` 在缓存中均为类 0。 [官方标签顺序和 qmask](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/dataloader.py#L9-L42) · [LYX 标签映射](../../extractor_reconstruction/prepare_inputs.py) · [前序输入验收](../../downstream_v2/DOWNSTREAM_INPUT_ADAPTER_AUDIT.md) · [本轮同 ID 核验](DATA_ID_AND_LABEL_RECEIPT.json)
- `qmask[T,B,2]` 对真实话语为男性 `[1,0]` 或女性 `[0,1]`，填充行全零；`umask[B,T]` 标记真实话语前缀。正式 V2 加载器校验 ID、原顺序、连续序号和时戳，再将图输入按 Dialogue 顺序打包，Train 只在对话间置换。V2 时间顺序对 46 个 Train 对话的 176 个位置及 5 个 Validation 对话的 28 个位置与发布缓存顺序不同，成员和说话人全部相同。指向同一 canonical 位置的 `modality_valid` 和 `label_mask` 分别控制观测与监督。CMERC 的 V2 正式主干在所有真实文本均可观察时保留发布实现的 padded BN 与 padded BiGRU，M³Net V2 正式主干在变长 batch 中始终使用 observed BN 与 packed BiGRU。IEMOCAP 的全部 Train／Validation 文本均有效，故这条差异实际发生，是 CMERC–M³Net 增益的额外混杂因素。 [V2 输入校验](../../downstream_v2/data.py) · [M³Net 文本编码](../../downstream_v2/m3net_adapter.py) · [CMERC 文本编码](../../downstream_v2/cmerc_adapter.py)

## 两项冻结权重检查

在 CPU 上重算 IEMOCAP Canonical Validation，固定 `28e868e` 三个 M³Net 最佳 checkpoint（seed 20261203、20261204、20261205，epoch 71、64、47），先逐一匹配选模收据和权重 SHA-256。用同一组 12 个变长 Dialogue、647 个真实话语、646 个已知标签。全程 `eval()` 和无梯度，不优化、不选模。Checkpoint 哈希和已知原始预测见 [正式训练报告](../../downstream_v2/M3NET_TRAINING_REPORT.md)。

固定每条消息进入图前的投影张量，以全观测关系执行发布的 PyG 路径和 V2 向量化图，直接比较图→分类 log-prob。对话长度范围 18–110，三个 Seed 的最大绝对差分别为 `2.10e-5`、`3.81e-6` 和 `9.54e-6`。兼容路径使用仓库已有 `HypergraphConv` 反向消息传递尺寸修正与仅供运行的 CPU 设备替换。此检查覆盖真实的变长图、学习后的边权及分类头。它固定了编码器输出，未将图算子近似误差和 padded GRU 差异合在一起。[原结构及等长前向测试](../../downstream_v2/M3NET_MASK_IMPLEMENTATION.md)

对同样三个权重只切换缺失 C100 零槽的视觉观测标记。保留零输入、原标签、packed 文本编码和话语顺序。

| Seed | 正式 Mask W-F1 | 零当观测 W-F1 | 正式 Mask Macro-F1 | 零当观测 Macro-F1 | 预测类别变化 | 其中视觉有效 |
|---|---:|---:|---:|---:|---:|---:|
| 20261203 | 58.975 | 58.540 | 58.953 | 57.994 | 31 | 16 |
| 20261204 | 55.679 | 56.539 | 54.237 | 54.998 | 18 | 14 |
| 20261205 | 57.975 | 57.660 | 55.609 | 55.359 | 11 | 11 |

正式掩码下，55 条缺失行的视觉融合块精确为零。把这些零当观测后，三个 Seed 的视觉融合块最大绝对值达到 17.853、10.308、22.731。视觉有效话语也发生预测变化，符合图上下文传播。W-F1 差值三种子方向不一致，均值只变动约 +0.036 个百分点。该对照检验的是固定 V2 权重对观测标记的敏感性，官方 DenseFace 表示的影响仍待独立比较。

签名 Train／Validation 分片中，视觉缺失为 318／55 条，分布于 72／9 个 Dialogue；全部对话仍至少有一条视觉有效。排除缺失视觉对应减少 636／110 条低频节点-超边 incidence，高频减少 31,834／6,950 条有向边，约占全观测高频图 3.82%／5.46%。高频计数对每个 Dialogue 使用 `3*n*(n-1)+6*n` 为全观测分母，`n*(n-1)-v*(v-1)+4*(n-v)` 为移除边数。这里 `n` 是话语数，`v` 是有视觉的真实话语数。 [V2 观测与图度计算](../../downstream_v2/cmerc_graph.py)

模型主干和优化配置的证据支持保留这套 V2 基线。复现性能时需继续跟踪特征生产链、作者未公开的选模口径及 M³Net／CMERC 不同的文本 Padding 处理。后者应在固定 Train／Validation 的受控比较中作为独立变量。在此轮已有观测中，高低频算子数值重写、类索引错位或学习率错误均没有得到证据支持。
