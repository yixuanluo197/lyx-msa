# IEMOCAP V2 3D-CNN 训练失效诊断

## 结论

旧版 48×48、8 FPS、16 帧、100 维方案的问题主要出在对未见对话的泛化。历史 Train loss 从 1.842 降至 1.156，Validation Accuracy 在 13.47%–18.42% 间波动。冻结权重用同一种全窗口评估重放，按类和对话取样的 Train 准确率为 77.08%，Validation 为 27.03%。小样本诊断支持过拟合，正式性能以全部 646 条有效 Validation 话语为准。目标说话人的人脸在旧尺寸中通常只有约 4×6 像素，同时类别先验、场景分布及窗口数量有可量化差异。这些因素可能共同影响泛化，历史结果无法识别各自的因果效应。

四个历史运行都记录到少量 AMP 回退。每个运行 960 个批次中最多跳过 2 次参数更新，最终参数均有限。未见持续数值失稳，也未在历史入口发现标签索引错误或 Train/Validation 使用不同像素预处理的证据。 [逐轮及数据诊断证据](diagnosis_baseline.json) · [历史训练收据](../formal/iemocap/TRAINING_EVIDENCE.json)

## 训练曲线、类别表现和 AMP

全部 48 轮的学习率、Train loss、Validation Accuracy、macro-F1、weighted-F1、预测分布、混淆矩阵和六类 Precision/Recall/F1 从四份历史 JSONL 重算并与训练收据校验。历史训练器没有保存逐轮 Validation loss、Train Accuracy/F1、逐步梯度或每轮 checkpoint，无法补全这些历史字段。下表的选中轮依照历史 Validation macro-F1、weighted-F1、最早轮次排序。

| 输入／读出 | 选中轮 | Train loss 首轮→末轮 | Validation Acc. | Macro-F1 | Weighted-F1 | 12 轮最高 Acc. |
|---|---:|---:|---:|---:|---:|---:|
| 32×32／100 | 3 | 1.757→1.264 | 17.80% | 15.36% | 15.69% | 18.58% |
| 32×32／512 | 3 | 1.830→1.111 | 18.58% | 14.64% | 14.98% | 21.83% |
| 48×48／100 | 12 | 1.842→1.156 | 18.27% | 15.60% | 17.21% | 18.42% |
| 48×48／512 | 11 | 1.996→0.964 | 17.96% | 15.89% | 17.25% | 19.97% |
| 固定预测 Train 多数类 `fru` | — | — | 26.63% | 7.01% | 11.20% | — |

四个分支全部 48 个评估点的 Accuracy 都低于多数类参照。选中的四组 macro-F1 和 weighted-F1 均高于这一参照，说明输出分布更丰富，但分类能力仍弱。32×32 两组最优在第 3 轮，随后训练损失持续下降、验证指标下滑。48×48 两组较晚达到最优，后半段的验证 F1 有回升，Accuracy 仍偏低。仅延长轮数能否改善这一差距，需要用共同训练协议对照。

| 48×48／100，类别 | Train 支持 | Validation 支持 | 预测数 | 正确数 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hap | 400 | 52 | 13 | 0 | 0.00% | 0.00% | 0.00% |
| sad | 771 | 68 | 140 | 21 | 15.00% | 30.88% | 20.19% |
| neu | 1,221 | 103 | 108 | 11 | 10.19% | 10.68% | 10.43% |
| ang | 831 | 102 | 72 | 26 | 36.11% | 25.49% | 29.89% |
| exc | 593 | 149 | 112 | 4 | 3.57% | 2.68% | 3.07% |
| fru | 1,296 | 172 | 201 | 56 | 27.86% | 32.56% | 30.03% |

该 checkpoint 的 52 条 `hap` 中有 23 条被判为 `neu`。149 条 `exc` 中有 74 条被判为 `fru`，36 条被判为 `neu`。模型仍输出过 112 次 `exc`，其中仅 4 次正确，问题也涉及类别混淆。512 维分支在 48×48 的选中轮识别了 4 条 `hap`，macro-F1 较 100 维高 0.29 个百分点，weighted-F1 高 0.04 个百分点，Accuracy 低 0.31 个百分点。这些都是同一 Seed 的历史差异。 [逐轮与全类别结果](diagnosis_baseline.json)

用原生推理图在同一个 48×48／100 的冻结权重上执行 CPU FP32 诊断，按 SHA-256 排序对每个类别、每个角色至多取来自 8 个不同对话的 8 条话语，使用全部窗口、平均 logits、无类别权重的 CE 和相同预测规则。Train 样本为 48 条、209 窗，Accuracy 77.08%、Macro-F1 77.40%、CE 0.989。Validation 样本为 37 条、130 窗，Accuracy 27.03%、Macro-F1 26.17%、CE 2.108。类别在 Validation 的对话支持有限，样本分布不同于全部 Validation。该结果用于检查训练与验证误差差距。

随后重放全部 646 条有效 Validation 话语的 2,406 个窗口。第 12 轮的混淆矩阵与历史 GPU 评估完全一致，无类别权重的 CE 为 2.238，六类均匀概率的参考 CE 为 1.792。每个窗口的 100 单元 ReLU 读出平均有 11.10% 单元为正。 [CPU 重放摘要](diagnosis_baseline.json)

| 输入／读出 | 每轮记录的 AMP scale | AdamW 每个参数张量的步数 | 与预期差 |
|---|---|---:|---:|
| 32×32／100 | 65,536→32,768→16,384 | 958 | 2 |
| 32×32／512 | 32,768 | 959 | 1 |
| 48×48／100 | 16,384 | 958 | 2 |
| 48×48／512 | 16,384 | 958 | 2 |

上述状态来自 `checkpoint_last.pt` 的最后 AdamW 和 GradScaler 状态。记录显示 AMP 的动态缩放纠正了少数批次的溢出。AdamW 的梯度二阶矩显示四个 Conv3D 的每个权重和偏置都收到过非零更新。48 像素两分支的全连接每个输出单元都收到过非零梯度，100／512 维的稠密权重分别有 74.19%／71.21% 的二阶矩非零。历史逐步梯度范数不可回溯，正式对照记录 unscale 后的分层梯度探针与 AMP 跳步。 [历史训练入口](../formal/iemocap/fit.py) · [诊断证据](diagnosis_baseline.json)

同一批固定的 16 条 Canonical Train 话语还用于比较真实 V100 上的 FP32 和缩放 AMP 前向与反传。随机初值和 48×48 无加权对照的选中权重均得到 16/16 相同预测，三个层组的梯度余弦均高于 0.9999。Conv3D 梯度相对 L2 差为 1.32% 和 1.19%，两次 CE 绝对差均小于 0.0003。该批次未更新参数。这与历史及新实验少量跳步一致，暂不支持 AMP 是主要原因。 [逐层精度探针](amp_probe.json) · [探针实现](probe_amp.py)

## 损失、窗口及数据

- 六类顺序为 `hap, sad, neu, ang, exc, fru`。标签顺序通过缓存、Train/Validation 清单和预测混淆矩阵相互核对。旧版传入从 Train 频数计算的逆平方根权重，依次为 1.3751、0.9905、0.7871、0.9540、1.1294、0.7639。batch 内是 PyTorch 正确的加权 CE，分母是该批权重之和。日志再按 batch 样本数平均这些分数，会与以全 epoch 权重之和归一化的严格全局加权 CE 略有差别，影响损失报告的口径。 [历史损失实现](../formal/iemocap/fit.py)
- 旧版每轮遍历所有可监督话语，每条只均匀抽一个候选窗，所以在话语层面没有长片重复计数。Validation 遍历所有窗口，对每条话语的 logits 取 float64 等权平均后做 argmax。由于分类头为线性层，这等价于先平均读出向量再分类。训练优化单窗 CE，验证依据话语聚合预测，目标粒度有差异。长话语在聚合中可能稀释仅短时可见的表情，单窗也可能采不到该表情。
- 两种历史缓存逐个话语核对了 ID、标签、解码帧数、有效标记和原视频哈希。32 与 48 像素的这些字段相同。Train 和 Validation 共享同一个 FFmpeg 版本、同一 RGB 归一化、角色选栏、边距、插值和尾帧复制策略。两者的像素处理一致，训练和验证的窗口抽样方式见上一条。 [缓存实现](../formal/iemocap/prepare_video.py) · [原生预处理](../iemocap/native_3dcnn.py)
- 5,163 条 Train 和 647 条 Validation 均通过解码和角色半栏规则。监督分别排除 51 条和 1 条未知标签，留下 5,112／646 条。六类已知标签的几何通过率均为 100%。半栏规则检查中缝和说话侧，并未在每帧检测、对齐演员脸部。历史人工核对的 Train／Validation 各 24 个脸中心落在相应半栏裁剪内。这批样本支持角色侧定位，不能度量真实全部表情细节的可用性。 [历史定位审计](../SPEAKER_MATCHING_V2.md)
- 标签和片段分布存在差异。Train 的 `exc` 为 593/5,112（11.60%），Validation 为 149/646（23.07%）。`hap` 在 Train 有 226/400 条来自 scripted dialogue，Validation 有 48/52 条。两个集合共享 S01–S04 四个录制场次，对话数依次为 Train 26/27/27/28、Validation 2/3/5/2。验证证据只覆盖未见对话，无法衡量对全新演员的泛化。全量半栏图像按 48 像素缩放后，演员、背景和黑边同时进入卷积，展平后 100 维模型约 1,008 万参数，512 维约 5,143 万参数。有限的独立对话和背景捷径是有依据的怀疑，需受控对照检验。 [类别和片段诊断](diagnosis_baseline.json)

### 目标人脸尺寸复核

用冻结 YuNet 和历史人工盲审的同一批 48 个可见人脸中心复核目标半栏。Train 和 Validation 各 8 条原视频、24 个锚点。沿旧版几何裁剪后把半栏双线性放大至 512×288 作诊断检测，沿用 0.60 检测和 0.30 NMS 阈值。将检测框投回半栏，定义唯一包含人工中心的框为匹配，再把宽高换算到原 V2 等比缩小后的输入。阈值和帧点在本轮诊断前均已固定。 [原始参考流程](../SPEAKER_MATCHING_V2.md) · [检测器](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [逐锚点收据](diagnosis_baseline.json)

| 划分 | 有检测框 | 唯一框覆盖人工中心 | 48 像素输入上的中位框宽×高 | 中位面积占输入 | 64 像素下的换算宽×高 |
|---|---:|---:|---:|---:|---:|
| Train | 24/24 | 22/24 | 3.53×5.71 px | 0.83% | 4.70×7.61 px |
| Validation | 24/24 | 16/24 | 3.79×5.78 px | 0.95% | 5.06×7.71 px |

两组框大小只针对成功匹配的锚点，唯一框覆盖率还受检测边界和人工中心偏差影响。未对全量视频运行检测。本项证实旧输入中人脸区域很小，宽度往往小于一个 5×5 空间卷积核。增加到 64 像素可部分缓解缩小。若整半栏对照仍不能满足验证门槛，保留原生 3D-CNN 主干并独立验证说话人脸部定位与对齐，是与本诊断直接对应的备用方案。

| 已知标签的时间配置 | Train 窗数 | Validation 窗数 | Train 单窗口 | Validation 单窗口 | Train 短于窗口 | Validation 短于窗口 |
|---|---:|---:|---:|---:|---:|---:|
| 8 FPS／16 帧，步长 8 | 20,864 | 2,406 | 821/5,112 | 108/646 | 687/5,112 | 95/646 |
| 8 FPS／32 帧，步长 16，同一 8 FPS 缓存推算 | 9,931 | 1,146 | 2,825/5,112 | 390/646 | 2,736/5,112 | 375/646 |

历史 16 帧方案的 Train／Validation 中位窗数均为 3，最大分别 29／14，时长分布会改变类别的输入。Validation `exc` 至少需要一次末帧填充的比例为 38/149，`sad` 为 2/68。32 帧方案覆盖约四秒，同时使一半以上话语填充尾帧。增大分辨率或帧长还会增大展平层并改变参数量，因此对照指标应按各方案的实际输入和容量共同解读。 [窗口统计](diagnosis_baseline.json)

## 100、512 和 342 的论文对应关系

- M³Net 正文指定 IEMOCAP 用 3D-CNN 提取视觉向量，附录说明 128 个 5³ 核、最大池化和激活。可核验的方法描述没有给出采样率、窗口、选栏、分辨率、FC 宽度或编码器权重。 [M³Net 正文 §4.2](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf#page=6) · [M³Net 补充材料 A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1)
- 100 维来自 CMN 对 RGB、128 个 5³ 核、3³ 最大池化及 100 单元 FC 的明确描述。DialogueRNN 论文说明复用了 Hazarika 等人的视觉提取思路。100 维优先衡量对有文献支撑的网络结构的忠实性。 [CMN §4.1.3](https://aclanthology.org/N18-1193.pdf#page=4) · [DialogueRNN §3](https://arxiv.org/pdf/1811.00405)
- 512 维对应 M³Net 代码中的 `3DCNN:512`，也对应 DialogueRNN 与 Poria 发布的历史 512 维视觉缓存。历史缓存和官方字典支持其接口，原始训练与推理参数仍未知。512 维保留为独立模型候选，可由控制实验决定是否更有用。 [M³Net 发布入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L345) · [DialogueRNN 归档](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/DialogueRNN/DialogueRNN_features.zip) · [历史缓存核验](../IEMOCAP_3DCNN_RECONSTRUCTION.md)
- M³Net 和 CMERC 公开入口的实际 `D_visual` 使用 `denseface:342`。这个接口属于发布缓存所装载的 DenseFace 表示。将原生 3D-CNN 输出改为 342 维会引入额外设计，当前比较范围为 100 和 512。 [CMERC 发布入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L492-L498) · [方法与发布资产对照](../ORIGINAL_METHOD_RECONSTRUCTION.md)

所有检查和重放使用固定 Canonical Train/Validation 及已有 checkpoint。没有加载 Test 话语、媒体或标签。
