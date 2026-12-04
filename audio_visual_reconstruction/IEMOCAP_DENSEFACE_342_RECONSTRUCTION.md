# IEMOCAP 从原始 AVI 重建 DenseFace 342 维

新链路从 Canonical 话语时间窗解码原始 AVI，定位目标演员的面部，逐帧运行冻结的 FER+ DenseNet-BC100，并保存话语级 342 维特征。网络遵循 MMIN 的公开源码，使用 LYX 已验证的同架构 FER+ 权重。CMERC 发布缓存的历史 checkpoint、裁剪和话语聚合参数仍未找到。 [跨库来源证据](DENSEFACE_CROSS_DATASET_COMPARISON.md) · [AVI 入口](iemocap_visual.py) · [冻结编码器](denseface.py)

## 原论文、缓存及实现的对应关系

CMERC 的 IEMOCAP 官方入口选择 `denseface:342`。其 `IEMOCAP_features.pkl` 和 MMGCN 发布文件逐字节一致，SHA-256 为 `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3`。MMGCN 采用 FER+ 上预训练的 DenseNet。M³Net 附录另外记录 IEMOCAP 3D-CNN。历史 C100 是后一方法的 LYX 复现资产，独立保留为比较分支。 [CMERC 入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_Multimodal_CVPR_2023_supplemental.pdf) · [C100 历史配置](../extractor_reconstruction_v2/iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json)

| 决策 | 实际采用配置 | 依据 |
|---|---|---|
| 架构 | DenseNet-BC100，增长率 12，三个块，FER+ 八类任务。输出最后 BN、ReLU 之后的 342 维空间平均池化 | MMIN 固定公开计算图和 `end_points['fc']` |
| 权重 | LYX FER+ V2 第 24 轮，摘要 `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39` | FER+ 仅 Train 拟合，按 FER+ Validation Macro-F1 选模。IEMOCAP 数据未参与编码器训练 |
| 模型像素 | 64×64 单通道灰度，像素均值 131.0754、标准差 47.858177 | MMIN 公开推理配置 |
| 解码及时间 | Canonical 原话语起止，FFmpeg 7.0.2，8 FPS，512×288 按比例缩放并补边，RGB | 已冻结 C100 前端及时间窗。8 FPS 属 LYX 参数 |
| 说话人 | 根据 Dialogue 和 Utterance 的角色标记校验目标栏和双栏中心接缝，然后只在目标栏用 YuNet 和五点几何建立持续轨迹 | 历史双栏独立标注和已签名的 C100 检测配置 |
| 裁剪 | B 目标脸视图，使用同一跟踪轨迹，按滚转矫正。正方形 1.60 倍脸框边长，中心向上 0.05 个脸高。输出尺寸重新设为 64 | B 几何来自 LYX，64 来自 MMIN。灰度变换为 OpenCV `COLOR_RGB2GRAY` |
| 聚合及缺失 | 只编码目标轨迹的直接检测且通过对齐的帧。等权均值在 float64 计算，输出 float32。没有可靠观察时写 `valid=false`、明确理由和零占位 | [近缘 M³ED 公开代码](https://github.com/AIM3-RUC/MDI-M3ED/blob/1dbffcbe3f5dd7eae624eb96ee1f7b6e8156419f/extract_fts/extract_visual_ft.py#L356-L380)采用逐话语均值。直接帧筛选、插值单独计数和时间窗是 LYX 决策 |

MMIN 源码接收已裁剪的人脸。IEMOCAP 双栏处理属于 LYX 原始视频接口的恢复工作。先前盲审使用未标记轨迹的目标脸参考，84 个锚点均为目标可见，其中 81 个被接受。B 裁剪的 81 个接受锚点均保留额头、眼睛和嘴部参考点，65 个保留完整近似人脸框。本轮复用前端与轨迹约束，在 64 像素重新计算仿射。检测率、接受率和既往盲审的目标定位证据分别解读。定位仍面临同栏旁观者和侧脸边界误差。 [原始 IEMOCAP 数据说明](https://sail.usc.edu/iemocap/iemocap_release.htm) · [历史独立人脸审计](../extractor_reconstruction_v2/iemocap_face_crop/FACE_CROP_QUALITY_AUDIT.md) · [MMIN 推理入口](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py)

将已封存的 84 个独立盲审坐标和原始帧摘要重新接到新 64 像素入口。Train 47/48 锚点被接受，Validation 34/36，被接受的 81 个目标脸与参考均匹配。空间准确率以接受锚点为分母。65/81 保留完整近似脸框，81/81 保留额头、眼睛和嘴部三个参考点，框 IoU 中位数为 0.603。接受帧上的输出脸框宽高分别约为 41×49 像素。该批参考覆盖目标可见的样本，无法据此估计目标完全不可见时的误接受率。结果保存在 `features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/blind_anchor_replay.{csv,json}`，CSV SHA-256 `0b9dafe0a321df459cd3b835b46861a2a7cfa4f38f68433d02c9df58a5cda93f`，JSON SHA-256 `97daf21f006b089fe74b9be72c133bb7396db96f41a149c57c4745ae41e63ab1`。 [原始封存盲审坐标](../extractor_reconstruction_v2/iemocap_face_crop/blind_face_reference.json) · [64 像素盲审重跑收据](evidence/iemocap_visual/BLIND_ANCHOR_REPLAY_RECEIPT.json)

## 输出键、冻结与重复性

每个分片按已冻结 Canonical 文件写入 Dialogue ID、Utterance ID、Canonical 话语索引、官方源话语索引、原始视频 SHA-256、`valid`、`missing_reason`、独立 `label_mask` 及逐话语帧数。解码 AVI 摘要在每个 Dialogue 读取前校验。帧侧记候选、几何可接受、轨迹直接观察和插值四种计数，便于独立检查检测及有效率。所有角色的形状、float32、有限数值、缺失原因与零占位逐行门控。

Train 和 Validation 使用原 AVI，无须读取 Test 标签。原 AVI 和未来替换版均通过同一 `run` 和 `prepare_crops`。指定 `--media-overrides` 时每个替换绑到 Canonical Dialogue ID、原视频 SHA、替换路径及 SHA，继续使用原话语时间窗。Validation 首个对话 50 条话语中 49 条有效，共 1,994 帧。1,944 帧出现通过几何约束的候选，1,885 帧获得直接可用人脸，8 帧插值被排除。重复从原始 AVI 解码，裁剪、缺失位和特征逐位相同。 [分片与替换入口](iemocap_visual.py)

将同一 AVI 复制到独立路径，用实际替换接口核验原始摘要和文件摘要后重新运行。两份输出的 13 个字段逐位相等，特征最大绝对差为 0，分片 SHA 均为 `dfe32a37a52c6466524bc261a5cc6e01dec76411935e5fa34e0abd26944a2c8b`。两次输入的字节完全相同，因此这项实测核验了替换路径与数据键绑定行为。运行收据 `features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/copy_equivalence.json` 的 SHA-256 为 `937ae63f0be51f55652626ffb3cf38419fe9146d54c11f86917964768ac7d0ea`。 [替换入口收据](evidence/iemocap_visual/EQUIVALENT_AVI_REPLAY_RECEIPT.json)

Test 前向入口核验全部下游选模锁的许可摘要、本链路 Validation 收据、Canonical 摘要、本代码和权重摘要。Test 运行参数来自冻结 Validation 收据。两个视频提取器均使用相同 FER+ 模型摘要，使用各自已审计的目标人物规则。对于下游，按 Dialogue 与 Utterance 键交接，双索引用于核实映射。 [同人脸编码接口](denseface.py) · [测试媒体冻结许可](media_freeze.py)

在项目根目录用冻结的 `cmerc-xp-repro` 环境运行。输出目录必须独立，输入清单和历史特征按原路径核验。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=features_reconstructed_v2/av_rebuild_20261204/iemocap_visual
for role in validation train; do
  python -uB -m audio_visual_reconstruction.iemocap_visual \
    --role "$role" --output "$out/$role.npz" --workers 10 \
    --device cuda:0 --frame-batch-size 32
done
python -uB -m audio_visual_reconstruction.iemocap_visual_probe \
  --input-directory "$out" --output "$out/probe.json"
```

## 三种视觉表示的比较方法

官方 342 维、历史 C100 100 维和新 342 维按话语键重新索引，并验证 Canonical 索引与官方源索引。三个视觉版本均有效、官方音频和当前冻结 COSMIC 文本均可用且标签已知的话语构成共同集合。仅用 Train 拟合标准化和固定的岭分类器，用 Validation 衡量视觉单模态以及固定文本和官方音频下的视觉增益。不同维数的 C100 和官方表示比较跨话语余弦几何的 Pearson 相关。仅同为 342 维的两份特征记录坐标级余弦与 Pearson，数值表征会受不同 checkpoint 带来的基底差异影响。 [成对核验及诊断脚本](iemocap_visual_probe.py)

### 全量 Validation 原始提取

Canonical 12 个对话的 647 条话语全部按键通过核验。原始 AVI 产生 22,155 个 8 FPS 采样帧，22,076 帧有任意检测，21,249 帧通过候选几何筛选，19,608 帧被接受为直接目标脸观察，223 个插值帧被排除。新模型 602 条话语有效，23 条因目标轨迹证据不足拒绝，22 条因同栏多脸轨迹难以可靠归属拒绝。所有拒绝保留原 ID 和时间位置。首对话完全重复解码和推理通过。运行耗时 391.21 秒，使用 Titan Xp FP32、10 个 CPU 工作者和 32 帧编码 batch，模型 GPU 峰值分配 87.7 MiB。Validation 输出 SHA-256 为 `76cc794f5ceb8cfa715120a69669af48a06839099bd0dd31505809d86562e5f4`，收据为 `7eb85690f8923b9abe40df46d1383348d53f937ffd6c8d7e8a0efed853e2cc0f`。 [Validation 分片收据](evidence/iemocap_visual/VALIDATION_RAW_RECEIPT.json)

| Validation 视觉来源 | 有效话语 | 有效率 | 逐话语向量 L2 范数中位数（共同集合） | 与官方的跨话语余弦几何 Pearson |
|---|---:|---:|---:|---:|
| 官方 DenseFace | 645/647 | 99.69% | 5.8504 | — |
| 历史 C100 | 592/647 | 91.50% | 47.2014 | 0.2991 |
| 新 DenseFace | 602/647 | 93.04% | 7.6186 | 0.5626 |

共同可比且监督已知的 590 条话语用于分布统计，跨话语几何固定抽 512 条。新 DenseFace 的余弦几何更接近公开特征，且较 C100 多覆盖 10 条话语。新旧 342 维逐话语余弦中位数为 0.3039，逐通道 Pearson 中位数为 0.0338。官方非零槽位只提供数值覆盖的参照，无法凭它确认目标人物标注质量。完整统计见 `features_reconstructed_v2/av_rebuild_20261204/iemocap_visual/validation_profile.json`，SHA-256 `ab8d2c66495f40aaf1aa6fc34103dffb7890a9a6a34ad917cbca07c45f6b8c9b`。 [共同 Validation 几何和分布统计](evidence/iemocap_visual/VALIDATION_PAIRED_PROFILE.json)

### 全量 Train 原始提取

Canonical 108 个对话的 5,163 条话语全部通过。4,887 条视觉有效（94.65%），197 条因目标轨迹不足缺失，76 条因候选轨迹歧义缺失，3 条因没有合格目标脸缺失。191,324 帧中 191,146 帧有候选，186,392 帧有几何合格候选，175,345 帧被接受为直接观测，1,034 个插值帧被排除。首个对话 53 条话语从原始 AVI 重复生成，两次逐位一致。运行耗时 2,046.44 秒，约 34 分 6 秒。Train 分片 SHA-256 `08b300f068492215c9cd99dd2d002f2be19cb0046d766a0c289e299651d2cdf1`，收据 SHA-256 `2abbc3a4b7e51716dab4ccf8c0c0c1d44ef0f09be07efcfb56b019f55adbcf0e`。 [Train 分片收据](evidence/iemocap_visual/TRAIN_RAW_RECEIPT.json)

官方和 C100 分别有 5,144 和 4,845 条有效 Train 视觉。对齐后共同可观测且监督已知的 Train 为 4,789 条。官方与新 DenseFace 的逐话语同坐标余弦中位数 0.2996、逐通道 Pearson 中位数 0.0113。相对官方的跨话语几何 Pearson 为 C100 的 0.2407 和新 DenseFace 的 0.4056，这与 Validation 的相对次序一致。 [Train 和 Validation 成对完整统计](evidence/iemocap_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)

### 共同集合 Validation 诊断

以下为训练样本 4,789 条和验证样本 590 条上的固定岭分类器。融合列始终用相同的 COSMIC 文本和官方音频，视觉增益为相比固定文本和音频的 Weighted-F1 百分点差。类别级指标、混淆矩阵与特征分布包含在读取分片后生成的收据中。 [诊断结果](evidence/iemocap_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)

| 视觉来源 | 视觉单模态 Accuracy / W-F1 / Macro-F1 | 与固定文本音频融合 Accuracy / W-F1 / Macro-F1 | 融合 W-F1 增益 |
|---|---:|---:|---:|
| 仅固定文本和音频 | — | 57.97 / 57.80 / 56.38 | — |
| 官方 DenseFace | 30.51 / 30.93 / 27.78 | 58.14 / 58.26 / 56.51 | +0.46 |
| 历史 C100 | 30.68 / 29.41 / 27.29 | 52.54 / 52.05 / 49.10 | −5.75 |
| 新 DenseFace | 28.81 / 28.67 / 24.27 | 58.81 / 58.82 / 56.66 | +1.02 |

新 DenseFace 的成对几何更接近官方，在相同文本和音频下有正的融合增益，视觉单模态 W-F1 为三路中最低。三条证据共同支持将新 DenseFace 作为可从 AVI 运行的候选送入正式 M³Net／CMERC 对照。历史 checkpoint 和数值等价仍未知。以上诊断只用 Train／Validation。正式模型差异由下游受控实验报告。 [完整 Train／Validation 诊断收据](evidence/iemocap_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)
