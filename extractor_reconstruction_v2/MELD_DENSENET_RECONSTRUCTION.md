# MELD FER+ DenseNet 方法级重建

**已恢复 DenseFace 的原生 342 维计算图及可验证的导入接口。正式特征生成等待能核验的 FER+ 预训练权重。** 本轮实测为固定初始化的工程试跑，无正式情感表示或性能结论。 [实现](meld/denseface.py) · [正式决策](FINAL_RECONSTRUCTION_DECISION.md)

## 证据分层

| 证据 | 可确认内容 |
| --- | --- |
| CMERC §3.2、M³Net §4.2 及附录 A | MELD 的视觉编码器是 FER+ 预训练 DenseNet。具体 checkpoint、采样、裁剪、说话人匹配和跨帧聚合未公开。 [CMERC](https://openreview.net/attachment?id=9KJsCWEJVe&name=pdf) · [M³Net 正文](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) |
| 发布代码和缓存 | M³Net 与 CMERC 的入口选 `denseface:342`。MELD 公开原始特征 pickle 与 MMGCN 固定版本逐字节一致，SHA-256 为 `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0`。MMGCN §4.2 同样描述 FER+ DenseNet。 [M³Net 入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L343) · [缓存与源码审计](../audits/cmerc_feature_extractor_20261129/VISUAL_EXTRACTOR_AUDIT.md) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) |
| 相关作者的 MMIN 实现 | MMIN 论文将其逐帧 342 维 FER+ 特征称为 DenseFace。固定提交公开了 TensorFlow 架构、灰度归一化和中间层位置。实现为最接近的可追溯架构线索，尚无证据显示该 checkpoint 或其预处理生成了 MMGCN 的 MELD pickle。 [MMIN §4.2](https://aclanthology.org/2021.acl-long.203.pdf) · [MMIN 提取器](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py#L10-L88) · [MMIN 网络](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py#L193-L295) |

## 架构和输入

实现保持 DenseNet-BC depth 100、增长率 12、3 个块、每块 16 个瓶颈和两处 0.5 压缩。灰度 64×64 输入经 24 通道、3×3、stride 2 的卷积得到 32×32。对应 TensorFlow SAME，偶数尺寸输入在底、右各补一像素。每个瓶颈先 BN/ReLU/1×1 输出 48 通道，再 BN/ReLU/3×3 输出 12 通道，按输入在前拼接。每块通道分别是 24→216、108→300、150→342。前两处块间压缩后做不补齐的 2×2 平均池化。第 3 块后经 BN、ReLU、空间全局均值，得到原生 342 维 `fc` 向量。FER+ 八分类头消费此向量，提取接口停在该头之前。 [MMIN 网络及 readout](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py#L193-L295) · [stride-2 stem](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py#L340-L367) · [DenseNet 论文](https://openaccess.thecvf.com/content_cvpr_2017/papers/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.pdf)

V2 使用 MMIN 的归一化 `(gray−131.0754)/47.858177` 和 64×64 单通道输入。待提取的 MELD MP4 已是话语片段。小样本前端以固定 8 Hz 解码，用开源 YuNet 检测人脸和关键点，以双眼和两嘴角中点做三点仿射对齐并跟踪。V1 纯检测、对齐、跟踪和音画同步函数以源码 SHA-256 固定，V2 单独存放配置、检测器副本、灰度帧包及权重。MMIN 从已裁好的人脸图像开始，当前对齐步骤属于 LYX 重建。每条话语选择通过匹配的单一轨迹，对该轨迹的原生逐帧嵌入求时间均值。近缘 M3ED 的轨迹聚合支持这一候选。缺失行是显式零占位并附原因。 [输入和匹配配置](meld/config.json) · [近缘 M3ED 逐帧聚合](https://github.com/AIM3-RUC/MDI-M3ED/blob/1dbffcbe3f5dd7eae624eb96ee1f7b6e8156419f/extract_fts/extract_visual_ft.py#L355-L427) · [说话人审计](SPEAKER_MATCHING_V2.md)

候选包括 8/12 Hz、音画同步与身份辅助音画同步、轨迹均值与中位数。8 Hz 和同步阈值沿用 V1 已冻结的前端，均值由相关上游用法支持。这三项只作为工程默认值。后续可用 Train 拟合身份或匹配参数、Validation 比较匹配准确率与覆盖。没有可用预训练权重时，随机初始化的输出不能提供表情质量选型依据。

## 权重和输入来源

| 资产 | 下载和使用判定 |
| --- | --- |
| 目标 TensorFlow `epoch-200` | MMIN 默认恢复路径存在于公开源码。在既有发布历史审计及本轮复查的上游 issue、公开模型检索中未找到可核验的 `.index/.data` 下载。MEmoBert / M3ED 的相关本机 `model_step_43.pt` 也缺少可核验发布文件。 [权重恢复审计](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md) · [MMIN 权重请求](https://github.com/AIM3-RUC/MMIN/issues/13) · [MMGCN 权重请求](https://github.com/hujingwen6666/MMGCN/issues/9) |
| DenseNet-BC100 k12 CIFAR-10 | 公开可下载，使用 RGB 和不同的训练任务。只作为结构参考。 [模型发布](https://github.com/osmr/pytorchcv) · [发布包](https://github.com/osmr/imgclsmob/releases/download/v0.0.189/densenet100_k12_bc_cifar10-0416-b9232829.pth.zip) |
| ONNX Model Zoo FER+ | 公开可下载，完成同类 FER+ 任务的不同架构。属于 V1 替代空间。 [原模型卡](https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/blob/4d016bfebdb4122b1f37511c5a9d40b5c87054a8/README.md) |
| 同架构、同 FER+ 任务的可验证权重 | 本轮未定位。如果仍无法取得，按本架构在合规取得的 FER+ 训练图像与八类投票标注上预训练，从 FER+ 训练范围固定留出验证，再冻结应用于 MELD。FER+ 仓库发布标注，基础 FER2013 图像需要另行取得。 [FER+ 官方仓库](https://github.com/microsoft/FERPlus) |

TensorFlow 导入接口核对 `.index` 和全部 `.data` 字节 SHA-256，要求 497 个关键推理张量名、形状和 dtype 对齐，将 TensorFlow HWIO 卷积核与分类矩阵转置为 PyTorch 布局。输出采用无 pickle NPZ。导入检查能证明字节、变量映射和维度，FER+ 训练来源须由独立发布记录确认。 [导入实现](meld/convert_mmin_checkpoint.py)

## Train／Validation 工程试跑

按已有 Canonical 共享小样本清单，每个角色取顺序前八条 MELD 话语。重新校验了每个 MP4 的 SHA-256 后解码。16 条中接受 13 条轨迹，共 313 帧。Train 接受 8/8，Validation 接受 5/8。两条多人候选分差不足，一条音画同步不足。三个失败行均留在 NPZ 中并有明确缺失原因。上述有效率表明阈值接受比例，匹配准确率见独立审计。无 Test 数据进入两步流程。 [匹配质量审计](SPEAKER_MATCHING_V2.md)

模型共 768,044 个可训练参数。它以种子 20261201 初始化，存入独立权重 NPZ 再用严格加载器读回。输出为有限 float32 `[16,342]`，两次前向逐元素一致。另行重跑原始 MP4 取帧、跟踪、初始化和推理，灰度包、权重、最终 NPZ 与两份收据均逐字节相同。独立 TensorFlow 合成 checkpoint 验证了 497 个张量的导入和 SAME 填充，全网络 `[2,342]` 和 PyTorch 结果的最大绝对差为 `5.66e-11`，错误哈希被拒绝。合成检查不包含目标预训练权重。

| 实验目录中的文件或仓库配置 | SHA-256 |
| --- | --- |
| `meld/config.json` | `be1bcccb79f4241f70593a20adc250b1645e566113dfc3b65e2ab4d70ee8a69b` |
| `features_reconstructed_v2/meld/assets/UNTRAINED_smoke_native_denseface.npz` | `116b577de40e990287cee3bbe6376356a99a1299989dbbdebab5b6715ba756f8` |
| `features_reconstructed_v2/meld/smoke/faces.npz` | `01f632d5a1243471048e3fa58edf4e55955669ff05647096b7bf974de92e8741` |
| `features_reconstructed_v2/meld/smoke/denseface_SMOKE_ONLY.npz` | `674ad4cbd5a0f81c959f2f17fa3f3f4674ecaa369b7b8f0e45a0ca4aa3058f06` |
| `features_reconstructed_v2/meld/smoke/tf_fixture/synthetic_converted.npz` | `9e56e374fe067d30f3c150606037129127f2652c19db9f9a24c271c626668b75` |

从仓库根目录复跑时，可在 V2 的新输出路径执行以下两步。图像前端用 V1 已核验的 OpenCV/FFmpeg 环境，模型用 PyTorch 1.13.1+cu117 CPU 与 NumPy 1.26.4。YuNet 独立副本应与配置中的公开 SHA-256 相符。

```bash
features_reconstructed/assets/visual/venv/bin/python -B extractor_reconstruction_v2/meld/face_inputs.py \
  --manifest features_reconstructed/clean_smoke_input_manifest.jsonl \
  --detector features_reconstructed_v2/meld/assets/face_detection_yunet_2023mar.onnx \
  --output features_reconstructed_v2/meld/smoke_new/faces.npz
/data2/yb/conda_envs/cmerc-xp-repro/bin/python -B extractor_reconstruction_v2/meld/extract_smoke.py \
  --face-inputs features_reconstructed_v2/meld/smoke_new/faces.npz \
  --initialize-smoke features_reconstructed_v2/meld/smoke_new/UNTRAINED.npz \
  --output features_reconstructed_v2/meld/smoke_new/denseface_SMOKE_ONLY.npz
```
