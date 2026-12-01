# MELD DenseFace FER+ 训练与冻结

## 权重核验与架构

MMIN 源码给出了 DenseFace 的计算图和默认的 `epoch-200` 路径。其公开仓库和视觉权重请求中未找到可核验的原 checkpoint。2026-10-09 旧实验的本地烟雾权重与 biggpu 正式 FER+ 权重均已定位。后者保留了 BC100／k12／三块／342 维的宏观架构，但采用对称 stem padding 与 PyTorch BatchNorm 默认设置。V2 的严格实现沿用 TensorFlow SAME 的底／右偏置 padding 和 `eps=0.001`，所以另行训练了相同任务的精确 V2 计算图。该选择避免把旧模型换张量名后称为同一前向。 [MMIN DenseFace 源码](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py) · [MMIN 权重请求](https://github.com/AIM3-RUC/MMIN/issues/13) · [MMGCN 权重请求](https://github.com/hujingwen6666/MMGCN/issues/9) · [V2 重建记录](../MELD_DENSENET_RECONSTRUCTION.md)

正式编码器直接调用 V2 的 `DenseFace`。单通道 64×64 输入经 3×3、stride 2 stem，三块各包含 16 个 DenseNet-BC 瓶颈，增长率 12，两个 transition 通道压缩系数 0.5。最终 BN、ReLU 和空间均值池化得到原生 342 维，八分类 Linear 层只用于 FER+ 监督。 [模型实现](../meld/denseface.py)

## FER+ 样本和隔离

FER2013 像素取固定的公开 Parquet 镜像。在 Train 与 Validation 中均逐像素按顺序重验原 Parquet 与本地 CSV，一致行数分别为 28,709 与 3,589。标签表来自 Microsoft FER+ 固定提交，下载字节的 SHA-256 与本机副本相同。按 Microsoft 发布约定，以源文件行序和 Usage 连接图像与标签，项目不使用 FER2013 原始七分类标签。十列投票按固定列序取最大项。丢弃全零投票、`unknown` 或 `NF` 获胜的行，保留八类标签。 [FER2013 像素来源](https://huggingface.co/datasets/AutumnQiu/fer2013) · [Microsoft FER+ 数据和划分](https://github.com/microsoft/FERPlus/tree/ae2128abf776409c93e50cf7c9d87180673314e6) · [逐行像素验证程序](meld/verify_ferplus_sources.py) · [验证收据](meld/SOURCE_LINKAGE_RECEIPT.json) · [固定输入摘要和参数](meld/train_config.json)

| 原始 FER+ Usage | 用途 | 原始行 | 八类有效 | 跳过 | 选模样本 |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | 唯一拟合数据 | 28,709 | 28,389 | 320 | — |
| PublicTest | 上游定义的 Validation | 3,589 | 3,553 | 36 | 3,276 |

原有 FER 划分中有 280 个公开验证图像行和 Train 图像的像素完全相同，共 270 个不同的重叠像素内容。过滤投票后，Validation 的 277 个有效行与有效 Train 像素重复。首个完成 epoch 之前即锁定选模规则，在标准 Validation 中排除这 277 行后按 macro-F1 选择最优，平分时取最早 epoch。完整的 3,553 行官方 Validation 另行计算，并同时保存在日志。角色仍沿官方定义，没有移动样本。`PrivateTest` 没有被解析，训练未加载任何 MELD 样本。 [选模实现](meld/train_ferplus.py)

## 运行与冻结验收

训练使用 seed 42、batch 128、Adam 1e-3、24 个预算 epoch、Validation 早停耐心值 8。仅 Training 使用 4 像素随机平移裁剪与 0.5 镜像。输入由 48×48 双线性重采样至 64×64，灰度使用 MMIN 固定常数 131.0754／47.858177。模型所有层均训练，AMP FP16 用于 Train，Validation 采用 FP32。首启的 fused Adam 在第一条参数更新时报 strides／layout 不匹配，没有形成选模结果。改用 foreach Adam 后启用独立远程运行 `lyx_v2_denseface_1201_foreach`。环境为 biggpu 的 V100 宿主 GPU 2、PyTorch 2.2.2+cu121、cuDNN 8902。 [训练入口](meld/train_ferplus.py) · [配置](meld/train_config.json)

24 个 epoch 全部完成，终止码为 0。训练与验证累计用时 727.94 秒，中位每轮 30.27 秒。第 24 轮在排除重复后的 Validation 取得最高 macro-F1，因而冻结该轮权重。每一轮的类别支持数、F1、混淆矩阵、loss 与耗时均已保存。 [完整训练记录](meld/TRAINING_HISTORY.json) · [选模及冻结收据](meld/TRAINING_RECEIPT.json) · [权重、检查点、日志和配置 SHA-256](meld/RUN_ARTIFACT_SHA256.json)

| FER+ Validation | 图像数 | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: | ---: |
| 排除 Train 重复像素后的选模集 | 3,276 | 83.06% | 62.19% | 82.48% |
| 完整八类有效验证集 | 3,553 | 83.51% | 64.69% | 82.92% |

冻结权重存放于 `features_reconstructed_v2/formal/meld/run_seed42/denseface_ferplus_frozen.npz`，SHA-256 为 `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39`。推理以 SHA-256、严格参数键、形状和 dtype 检查加载，在 `eval()` 中关闭参数梯度。该权重由本轮 FER+ 训练产生，遵循 MMIN 的计算图，来源与 CMERC 发布特征中的原 checkpoint 分开记录。

原视频验收按固定 V2 盲审名单选取 Canonical Train、Validation 各 12 条，并逐条核对原视频 SHA-256。两个独立进程使用新冻结的说话人匹配规则，输出逐字节相同的 177 张灰度裁剪，共接受 Train 7 条、Validation 4 条。11 条没有通过说话人镜头验证，2 条没有稳定人脸。这些数字表示固定样本上的裁剪覆盖率。 [原视频复跑入口](meld/verify_frozen.py) · [说话人匹配审计](MELD_SPEAKER_MATCHING_CORRECTION.md)

两个独立的冻结 DenseFace 前向进程输出相同 SHA-256 的 `[24, 342]` float32 文件。通过 ID 和话语顺序、有限值、有效行非零、无效行 `valid=false` 与 `missing_reason` 一致性检查。无效行的零向量与有效特征一同保存标记。特征为最终全局均值池化之后、八分类头之前的表示，话语内对接受帧作等权均值。 [原视频及冻结特征验收收据](meld/FROZEN_VIDEO_SMOKE_RECEIPT.json)

视觉编码器已冻结并通过 Canonical Train／Validation 小样本验收。独立的冻结后匹配入口可验证无标签 Canonical 角色清单；本次实际视频回放限于 Train／Validation。批量接入时需使用该入口并保留拒绝原因。全量视觉有效率仍待统计。 [冻结后匹配入口](speaker/inference.py)
