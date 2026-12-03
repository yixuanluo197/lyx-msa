# IEMOCAP 官方 M³Net 前向恢复

本轮训练在 Canonical Dialogue 成员不变的前提下恢复发布版 IEMOCAP 计算路径。两条分支使用相同的模型类、学习参数、初始化规则与三模态输入。官方兼容分支按发布 loader 语义处理 DenseFace 的全零向量。Mask-aware 分支继续使用已有 V2 的独立观测掩码。每个种子中，两条分支新初始化的 state dict 逐参数一致。 [运行适配器](adapters.py) · [官方发布入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train.py)

| 环节 | Official Compatibility | Mask-aware V2 |
|---|---|---|
| 四路文本处理 | 四个 1024 维 `BatchNorm1d` 各自在 `B×T` 全矩形归一化，包含由本 batch 最长对话决定的右填充。求平均后线性投到 512 维。 | M³Net 对真实文本行做 BN 后归平均；CMERC 对全部真实文本有效的对话仍用 V2 的原始 padded BN。 |
| 时序 | 普通两层双向 GRU，每方向 256 hidden，层间 dropout 0.5。后向 GRU 看到右填充；等到建图前才按照各真实长度去掉填充。 | V2 M³Net 由 packed BiGRU 排除 padding。V2 CMERC 在本轮全部真实文本有效时仍保留 padded BiGRU。 |
| 音频、视觉投影 | 1582→512 与 342→512 的带偏置线性层。官方视觉没有缺失 mask，全零的真实视觉行进入视觉投影、低频、高频和融合。 | 在视觉缺失位置屏蔽投影、边关联、节点度和最终视觉贡献；对话文本和音频仍在原位置。 |
| 图与次序 | 每对话三条模态内超边随后是逐话语的跨模态超边。保持发布实现的对话×模态×话语的节点权重索引和原始 batch 内前缀偏移。高频图包含同模态跨话语有向边与同话语模态间有向边。三层低频、四层高频。 | 同一参数槽索引，排除缺失模态关联并按有效邻居重算归一化；不会按缺失重新编号。 |
| 说话人与融合 | 沿用两类 `qmask` 和文本节点上的说话人嵌入；按照文本、音频、视觉拼接各模态低频和高频块。保留 dropout 0.5、ReLU 和 3072→6 分类头。 | 同一参数、拼接及输出，缺失视觉块为零。 |
| 监督 | 同一类别逆先验加权 NLL，使用实验组的独立标签掩码。CMERC 沿用同组 M³Net 难度、五路参考、HSCL 和原始置信约束。 | 同一出发点。已缺失视觉不会被计入该模态的 CC 和 HSCL。 |

论文把归一化描述为 LayerNorm，官方 IEMOCAP 命令实际选择 `--norm BN`，本次重现代码所执行的 BN。在 legacy 模型里超图注意力、位置嵌入、模态嵌入均关闭，`windowp/windowf=10` 属于其他图路径。低频与高频层使用向量化等价实现，保持图关联、权重槽、特征顺序和消息归一化；不会声称浮点加法逐位相同。 [M³Net 发布模型](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model.py#L720-L870) · [CMERC 发布命令](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L28-L45) · [发布图构造](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_hyper.py#L136-L360) · [向量化图](../downstream_v2/cmerc_graph.py)

## CMERC 发布版内部五视图

官方兼容分支蒙蔽模态时沿用 `x.mean(dim=0).repeat(T,1,1)` 的数值语义。分母是动态填充后的最长对话，每个对话的均值写进全部 `T` 槽。对文本，这会改变后向 GRU 所见的右端输入。DenseFace 全零视觉行在原始分支是一项输入，在视觉替换视图也会获得均值。Mask-aware 分支以每段真实观察数计算，且只对实际可观察位置替换。两种图情境视图分别去掉同说话人或跨说话人的同模态时序边。它们是发布训练算法和难度计算所用的内部参考分支。 [发布训练五视图](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L229-L357) · [发布难度入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/caldiff/cal_diff.py#L226-L361)

## 验收与解释边界

使用 PyTorch 1.13.1+cu117 与 PyG 2.4.0。对照为现有仓库的非因果发布类，原 Python/PyG 路径保留，测试仅为 CPU 把硬编码 `.cuda()` 调用重定向到原张量。仓库已有的 PyG 反向消息传递 `size` 轴顺序兼容修正也适用于此对照；官方仓库和 LYX、实验代码的原版路径仍各自保留。用不同长度、小批内双说话人、真实时间槽中的两个全零 342 维视觉行，以及非均匀超边和节点槽权重进行比较。 [历史 PyG 兼容实现](../HypergraphConv.py) · [运行收据](OFFICIAL_FORWARD_PARITY_RECEIPT.json)

| 已运行的检查 | M³Net | CMERC |
|---|---:|---:|
| Eval 最大绝对 log-prob 差 | `2.38e-7` | `2.38e-7` |
| Train 最大绝对 log-prob 差 | `2.38e-7` | `2.38e-7` |
| Train 加权 NLL 绝对差 | `1.19e-7` | `1.19e-7` |
| 六组代表性参数梯度最大绝对差 | `5.96e-8` | `5.96e-8` |
| 四路 BN 运行均值、方差、计数 | 逐位一致 | 逐位一致 |
| 发布 CMERC 五路参考逐路最大绝对 log-prob 差 | 不适用 | 各路 `2.38e-7` |
| 视觉缺失位置的融合绝对峰值，兼容／Mask-aware | `0.47017`／`0` | `0.47017`／`0` |

反向覆盖视觉线性投影、GRU、学习的超边和节点槽权重、高频门控及分类头。五视图逐一对照原生 `Model`、`Model_Intra`、`Model_Inter`，使用发布代码的 `repeat` 方法，并按真实行比对。这个测试验证数值相符和缺失语义，无法证明不同 GPU 的逐轮浮点轨迹完全相同。保持第一段短对话的图槽位，仅改变是否与更长对话同批，兼容分支的短对话 logit 最大差 `0.00467`，说明同一权重的预测也依赖动态 padding。正式训练恢复固定官方顺序并对两条分支使用同批组织。 [对照收据](OFFICIAL_FORWARD_PARITY_RECEIPT.json)
