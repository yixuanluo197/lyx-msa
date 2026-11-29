# CMERC 视觉提取器来源审计

IEMOCAP 和 MELD 的 CMERC 发布代码均消费 342 维话语级 `denseface` 向量。实际使用的两个 raw pickle 与 2021 年 MMGCN 仓库的官方 pickle 字节级一致。MMGCN 论文 §4.2 将其视觉特征描述为 FER+ 预训练 DenseNet 的面部表情特征。这是当前能直接关联到发布文件的模型家族证据。两套数据的原始 checkpoint、逐帧处理过程及生成 pickle 的脚本仍未获得，clean reconstruction 判定均为 **BLOCKED**。 [MMGCN 论文 §4.2](https://aclanthology.org/2021.acl-long.440.pdf) · [CMERC 官方训练入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498)

## 论文、代码与文件的证据

| 层级 | 确认的内容 | 可支持的结论 |
| --- | --- | --- |
| CMERC 论文 §3.2 | 视觉模态用预训练 DenseNet。正文没有指明深度、权重版本或输入处理参数 | 论文给出网络家族。 [论文公开版本](https://openreview.net/attachment?id=9KJsCWEJVe&name=pdf) |
| M³Net 论文 §4.2 和补充材料 A | MELD 用 FER+ 预训练 DenseNet。IEMOCAP 写的是 3D-CNN，附录给出 128 个特征图、大小为 5 的 3D filter、max pooling 及 activation | M³Net 的论文级描述按数据集区分。附录没有 checkpoint 或原视频到发布 pickle 的映射。 [论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf) · [补充材料](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) |
| M³Net 与 CMERC 官方代码 | 维度字典列出 `3DCNN:512` 和 `denseface:342`，两份训练入口均无条件设置 `D_visual = feat2dim['denseface']`。CMERC 数据加载器从两个 raw pickle 的槽 5 取 `videoVisual`，将数组转为 float32 张量 | 当前公开运行路径对两个数据集都接收 342 维向量。代码里有 512 维条目，所核对的运行路径未选择该条目。 [M³Net 入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L343) · [CMERC 入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [CMERC 加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L8-L100) |
| MMGCN 发布文件与论文 | 以固定提交 `85732d984f70c1c84dd47c81aa97f1271397b899` 流式下载两个公开 pickle，SHA-256 与当前 CMERC 文件一致。MMGCN §4.2 在两套输入的提取说明中公开了 FER+ 预训练 DenseNet | 发布文件可追溯到 MMGCN。IEMOCAP 的 M³Net 论文 3D-CNN 说法不能作为 CMERC 发布文件的生产记录。 [IEMOCAP 文件](https://raw.githubusercontent.com/hujingwen6666/MMGCN/85732d984f70c1c84dd47c81aa97f1271397b899/IEMOCAP_features/IEMOCAP_features.pkl) · [MELD 文件](https://raw.githubusercontent.com/hujingwen6666/MMGCN/85732d984f70c1c84dd47c81aa97f1271397b899/MELD_features/MELD_features_raw1.pkl) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) |

本机 `/data2/yb/paper/M3NET/ERC_features.zip` 与 CMERC 发布包存档的 SHA-256 一致。M³Net 本地解包的四个 pickle 也分别与 CMERC 一致。这个事实证实特征包复用，不能确定两篇论文实验在作者环境下的所有运行设置。CMERC 所引的 Wen 等 DIMMN 论文 §3.1.3 描述视觉小节，但没有给出可复现的 DenseNet 提取配置。 [M³Net 下载说明](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md#L13-L27) · [DIMMN 论文](https://www.sentic.net/dynamic-interactive-multiview-memory-network-for-emotion-recognition-in-conversation.pdf)

## 实际特征形状与数据类型

按已冻结 Canonical Split，仅索引各 pickle 的 `videoVisual` 与话语 ID 槽位，检查全部 Train 和 Validation。每个 Dialogue 的视觉矩阵均为 `[话语数,342]`，每个话语一行，无独立视频帧轴。两套数据均没有 NaN、Inf 或负视觉坐标。

| 数据集 | Split | Dialogue | 话语行 | 原始容器与 NumPy dtype | 全零话语行 |
| --- | --- | ---: | ---: | --- | ---: |
| IEMOCAP | Train | 108 | 5,163 | 每个 Dialogue 为 list，`np.asarray` 得 float64 | 19 |
| IEMOCAP | Validation | 12 | 647 | 每个 Dialogue 为 list，`np.asarray` 得 float64 | 2 |
| MELD | Train | 1,038 | 9,989 | ndarray，float64 9,918 行，float32 71 行 | 3,407 |
| MELD | Validation | 114 | 1,109 | ndarray，float64 1,104 行，float32 5 行 | 95 |

零行的数值和位置属于发布特征事实。原始视频缺失、人脸检测失败、说话人选择及其他零值来源无法从数组反推。CMERC 模型中的线性映射是下游特征编码的一部分，发布的 CMERC checkpoint 也用于下游推理。 [CMERC 模型](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L625-L645) · [CMERC 权重与特征下载说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23)

## 公开提取代码与权重状态

**MMIN 的 DenseFace 是可定位的实现线索。** MMIN 与 MMGCN 共有作者 Jinming Zhao、Qin Jin。MMIN 论文 §4.2 将其 FER+ DenseNet 每检测帧的 342 维特征称为 Denseface。MMIN 在提交 `69a45fedff66fa0da74205ad425440c1ee8f6d1f` 公开了 TensorFlow 版提取器。它实装 DenseNet-BC depth 100、growth 12、3 blocks、transition reduction 0.5，FER+ 8 类。方法输入为已经裁好的人脸图像，BGR 转灰度、缩放至 64×64，以均值 131.0754 和标准差 47.858177 归一化，推理时 `is_training=False`。逐图的 342 维向量取自 `end_points['fc']`。该张量是网络最后的 BN、ReLU 和全局空间平均池化之后、分类矩阵之前的特征。空间平均池化的代码不能用于确定 MMGCN 话语级时间聚合。MMIN 可选前帧补缺，不启用且路径缺失时返回一行零值。这些细节只归属于已核对的 MMIN 源码。 [MMIN 论文](https://aclanthology.org/2021.acl-long.203.pdf) · [提取器源码](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py#L10-L88) · [DenseNet 实现](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py#L265-L295)

MMIN 源码默认读取作者本机的 `/data2/zjm/tools/FER_models/denseface/DenseNet-BC_growth-rate12_depth100_FERPlus/model/epoch-200`。检查了固定提交源码树、公开 releases 和本地匹配文件，未找到该 checkpoint 的 .index、.data 或可绑定的转换权重。MMIN README 的数据下载项是预处理特征。MMGCN 自己的公开实现树仅提供特征与下游代码，关于原视频提取和 FER+ 权重的 issue 查到时没有作者提供的脚本或权重。 [MMIN 发布说明](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/README.md#L13-L55) · [MMGCN 权重与提取问题](https://github.com/hujingwen6666/MMGCN/issues/9) · [MMGCN 原始提取代码问题](https://github.com/hujingwen6666/MMGCN/issues/11) · [MMIN 原始提取器问题](https://github.com/AIM3-RUC/MMIN/issues/13)

**MEmoBert 提供另一个关联实现。** 提交 `424af0bd9851ea831d0625df8010a8c931d8d26f` 的 MELD 工具支持 SeetaFace / OpenFace 输入目录、说话人和逐帧置信度记录，使用 MELD 均值 67.61417、标准差 37.89171，并保留帧索引和中间层特征；IEMOCAP 工具另有 OpenFace / SeetaFace / AffectNet 分支。代码产物为逐帧特征 HDF5。该库也有同名的 baseline 脚本，引用作者私有的 `model_step_43.pt`，其路径实际写的是 IEMOCAP，不能据文件夹名当作 MELD 的生产记录。未发现这些入口写入字节一致的 MMGCN pickle 的关联证据，两处默认权重和预处理也无法相互替代。 [MELD 提取入口](https://github.com/AIM3-RUC/MEmoBert/blob/424af0bd9851ea831d0625df8010a8c931d8d26f/preprocess/MELD/extract_denseface_comparE.py#L95-L163) · [MELD 参数](https://github.com/AIM3-RUC/MEmoBert/blob/424af0bd9851ea831d0625df8010a8c931d8d26f/preprocess/MELD/extract_denseface_comparE.py#L274-L303) · [IEMOCAP 分支](https://github.com/AIM3-RUC/MEmoBert/blob/424af0bd9851ea831d0625df8010a8c931d8d26f/preprocess/iemocap/extract_feats.py#L193-L225) · [baseline 源码](https://github.com/AIM3-RUC/MEmoBert/blob/424af0bd9851ea831d0625df8010a8c931d8d26f/preprocess/MELD/baseline/make_torch_denseface.py#L55-L85)

## 重建判定

两套数据均缺少能关联到发布特征的视觉 checkpoint、原始运行配置、媒体输入版本与剪辑边界、解码和帧采样、检测／对齐／跟踪与说话人选择、人脸裁剪、归一化、帧到话语的聚合和缺失回退规则。已知的 342 维形状与 MMGCN 文件字节相等都无法验证上述细节。本次未运行视觉模型，clean 样本数为 0，MAE、RMSE、最大误差、余弦相似度和逐话语一致率均为不可计算。现有 342 维原特征可提供冻结的未受扰输入。原始视频干扰进入后续实验仍需完整生产链及 Train／Validation 重建通过。

## 主要文件 SHA-256

| 文件 | SHA-256 |
| --- | --- |
| CMERC／M³Net 本地特征压缩包 `ERC_features.zip` | `716e24a9852d2babfcd7bab977b94fe0a59b78aa3f8a9ab568215e1236f8b627` |
| CMERC／M³Net／MMGCN `IEMOCAP_features.pkl` | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` |
| CMERC／M³Net／MMGCN `MELD_features_raw1.pkl` | `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` |
| MMGCN 论文 PDF | `a5fdf9b0a784a8d8cee58ed91e4c029de0a7b4644d8bed503bda93caf3113ac6` |
| M³Net 补充材料 PDF | `088844e1d0d255fb40a5525c28aef4fad9f3b9fb1e713a3c601c7dfce180b02b` |
| DIMMN 论文 PDF | `65dda1b985e8aab11eb473ed4ab545989a2634f80034f9c16a34eceb6b91a13c` |
| MMIN 论文 PDF | `24f442709546cfe82573ac833923afd57672a223bcb4f047b18823105a59a154` |
| MMIN `denseface_extractor.py` | `38974f267311725908ade67be3aa5ea2f4908c4989523c2365565e04bd4ecd7c` |
| MMIN `vision_network/models/dense_net.py` | `f96622b442db26a1528cb99358c68abe08aa509e575120fdb725b607912624c8` |
| MMIN `README.md` | `b8ae1ff14d598f3ec431eff1f46ed714e23919c2dc95af498bb96107eef7db9b` |
| MEmoBert `MELD/extract_denseface_comparE.py` | `cea9e9d8f52bcc16b90e781f8043ce0a5e842c383f57f582755a49c5413ca082` |
| MEmoBert `iemocap/extract_feats.py` | `7a8a85204d595527527672bf3112f063ac61f213a3e5820e26496e94365b820b` |
| MEmoBert `MELD/baseline/make_torch_denseface.py` | `692e2d966a8118c2a261e321fa3208a5605d78ca663751d78fb93350140c87e1` |

本机备份 `/data2/yb/paper/GCNet_repro_iemocap4_fold5_10seed_20260819/baseline-mmin/preprocess/tools/` 下的 DenseFace 提取器和网络实现与 MMIN 对应公开源码同哈希。该备份属于独立实验来源。
