# 两库 DenseFace 来源与共享编码器核验

本轮使用同一个冻结的 LYX FER+ DenseNet-BC100 对 IEMOCAP 和 MELD 的裁剪人脸编码。两库共享灰度归一化、原生 342 维读出和帧编码权重，沿用各自的视频与说话人对齐流程。官方历史权重是否共享仍无法确认。 [共享实现](denseface.py) · [IEMOCAP 原始 AVI](IEMOCAP_DENSEFACE_342_RECONSTRUCTION.md) · [MELD 原始 MP4](MELD_DENSEFACE_342_RECONSTRUCTION.md)

| 问题 | CMERC 发布缓存能证明的事实 | 本轮 LYX 配方 |
|---|---|---|
| 网络架构 | 两库均读取 342 维。其 MMGCN 来源可按文件字节确认。论文共同描述 FER+ 预训练 DenseNet，精确层级未经历史生产脚本确认 | 使用相关作者 MMIN 发布的 DenseNet-BC100 架构，增长率 12、三个块各 16 个瓶颈、两处 0.5 压缩 |
| 预训练任务 | 两库均有 MMGCN 的 FER+ 任务证据。逐库训练配方和使用的数据版本未公开 | 同一八分类 FER+ 权重，Canonical 视频只用于特征提取和下游对照 |
| Checkpoint | 未找到能与官方缓存绑定的原始权重。MMIN 源码指向其作者机器的 `epoch-200` | 共享已核验的 V2 FER+ 第 24 轮权重，SHA-256 `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39` |
| 输入 | 跨库历史尺寸、灰度处理和归一化未知 | 单通道灰度 64×64，均值 131.0754、标准差 47.858177，采用 MMIN 推理参数 |
| 帧采样和话语特征 | MMIN 给出逐帧 `fc`，其源码不确定 MMGCN 历史话语级采样和聚合 | 从视频时间窗采样，对接受的帧向量取等权均值。保留各库自己的采样、拒绝与缺失配置 |
| 人脸／说话人 | 两库历史检测、跟踪、裁剪和身份选择算法未知 | IEMOCAP 用目标演员双栏与 YuNet 连贯轨迹。MELD 用镜头、YuNet、SFace、音画同步及嘴部运动的匹配规则 |

### 发布特征与 MMIN 的关联范围

CMERC 公开入口及加载器为两库选择 `denseface:342`，视觉取 raw pickle 的零基槽 5。其两份缓存与固定提交 `85732d984f70c1c84dd47c81aa97f1271397b899` 的 MMGCN 原始发布文件逐字节一致。IEMOCAP SHA-256 为 `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3`，MELD 为 `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0`。M³Net 附录另述 IEMOCAP 使用 3D-CNN，这是一项论文方法线索。恢复 CMERC 发布输入以公开实际读取的 DenseFace 为准。 [CMERC 入口和维度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_Multimodal_CVPR_2023_supplemental.pdf)

MMIN 与 MMGCN 有共同作者，MMIN 论文公开了 FER+ 上训练的 DenseNet 逐检测帧 342 维特征。固定提交 `69a45fedff66fa0da74205ad425440c1ee8f6d1f` 的 `denseface_extractor.py` 从已裁好的人脸读图、转灰度、缩放和标准化，读出 `end_points['fc']`。stem 为 24 通道 3×3 stride 2，TensorFlow SAME 在右侧和底部各补一个像素。三块和两处压缩后的通道走向为 `24→216→108→300→150→342`。最终 BN、ReLU 和空间平均池化在八分类头之前形成 342 维向量。支撑该架构的是 MMIN 源码，以及 V2 对 497 个推理变量和合成 checkpoint 所做的 TensorFlow／PyTorch 对照。 [MMIN 论文](https://aclanthology.org/2021.acl-long.203.pdf) · [提取器](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py) · [网络定义](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py) · [计算图对照](../extractor_reconstruction_v2/MELD_DENSENET_RECONSTRUCTION.md)

同一组织发布的 M³ED 代码提供另一个 342 维 DenseFace 入口，也有逐话语帧级取均值的公开实现。它的默认归一化为 63.987095／43.00519，模型路径指向作者本地 `model_step_43.pt`，与 MMIN 的公开推理参数有差异。这是时间聚合的近缘依据，历史缓存使用哪份权重和归一化仍以各自来源为准。 [M³ED DenseFace 配置](https://github.com/AIM3-RUC/MDI-M3ED/blob/1dbffcbe3f5dd7eae624eb96ee1f7b6e8156419f/extract_fts/extract_visual_ft.py#L14-L29) · [M³ED 话语聚合](https://github.com/AIM3-RUC/MDI-M3ED/blob/1dbffcbe3f5dd7eae624eb96ee1f7b6e8156419f/extract_fts/extract_visual_ft.py#L356-L380)

### 权重和训练证据

本轮重新查了 MMIN 固定提交的 Git 树和 GitHub Releases。仓库包含推理源码、通用 FER+ 训练入口和数据加载器，Releases 为空。`run_dense_net.py` 的公开 FER+ 默认配置是 batch 64、100 轮、初始学习率 0.001，第 50 和 75 轮降低学习率。模型训练图使用 Nesterov Momentum。推理入口指向不同的 `epoch-200`，公开资料没有把默认训练配置或这个文件名关联到两个 MMGCN pickle 的实际生产。`preprocess/IEMOCAP/make_torch_denseface.py` 的公开内容是 ComParE 音频处理与训练统计，文件名本身不构成视觉代码或权重证据。 [FER+ 训练入口](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/run_dense_net.py) · [同名脚本内容](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/IEMOCAP/make_torch_denseface.py) · [MMIN 权重请求](https://github.com/AIM3-RUC/MMIN/issues/13) · [MMGCN 视觉来源请求](https://github.com/hujingwen6666/MMGCN/issues/9)

保留 V2 已拟合的同任务权重作为 MMIN 架构下的重建资产。训练只使用 FER+ `Training` 的 28,389 个有效八分类样本。第 24 轮以 3,276 个排除训练重复像素的 FER+ `PublicTest` 样本选模，Accuracy 83.06%、Macro-F1 62.19%、Weighted-F1 82.48%。LYX 的 Adam、24 轮预算、训练增强和去重选模有独立记录。另随机初始化一份相同结构无法恢复历史 checkpoint，因此本轮沿用已实测的同任务权重。 [FER+ 冻结收据和训练配置](../extractor_reconstruction_v2/formal/MELD_DENSENET_TRAINING_REPORT.md)

共享 wrapper 的计算实测使用原有 Train／Validation 裁剪夹具 177 帧、24 个话语。CPU FP32、帧 batch 16 时，逐帧、平均池化和占位流程与旧 V2 入口的 24×342 输出逐位相等，最大绝对差 0。错误权重摘要被拒绝。原始帧夹具 SHA-256 为 `340bad0ae3aa941881dfa4541ecd580cd1f7e390a2facc2575538a24b8a8357d`，运行收据保存在 `features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/shared_encoder_parity.json`。这项实测验证了共享编码器的兼容性。两种原始媒体的对齐质量和下游效果由各自 Train／Validation 报告给出。 [共享编码器逐话语重跑收据](evidence/iemocap_visual/SHARED_ENCODER_PARITY_RECEIPT.json)

| 固定来源 | SHA-256 |
|---|---|
| MMIN `denseface_extractor.py` | `38974f267311725908ade67be3aa5ea2f4908c4989523c2365565e04bd4ecd7c` |
| MMIN `dense_net.py` | `f96622b442db26a1528cb99358c68abe08aa509e575120fdb725b607912624c8` |
| MMIN `run_dense_net.py` | `c866a09044aa300f0c04544e7338b702c6589003bb8210baf8e2a4a035e05bfe` |
| LYX V2 DenseFace 模型源码 | `ce1127abb2d58d26e3b7966d0b8b14e5cbc6e9652525d48c309424cf89a1b54f` |

**结论。** 两库可在本轮共享同一个 FER+ 编码器，原始 AVI 和 MP4 的检测、目标脸选择和样本有效位仍按各自视频结构执行。两库官方特征是否使用同一 checkpoint、相同预处理和相同时间聚合现阶段未知。
