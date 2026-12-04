# MELD DenseFace 342 维原视频重建

采用冻结的 LYX V2 FER+ 八分类 DenseFace 权重和原 V2 标签无关的视频匹配流程。该编码器恢复了 MMIN 公开 DenseFace 的计算图与中间层接口，当前权重由 LYX 在 FER+ 上训练。CMERC 发布特征可作为同键对照，现有证据尚无法把发布向量与 MMIN 的原始 checkpoint 或具体视频读取流程绑定。 [跨数据集证据](DENSEFACE_CROSS_DATASET_COMPARISON.md) · [MMIN DenseFace 接口](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py)

## 上游与 LYX 的对应

| 项目 | 上游证据 | 当前采用规则 |
| --- | --- | --- |
| DenseFace 网络 | MMIN 固定提交 `69a45fe` 的 TensorFlow DenseNet-BC100，k=12，三个块，transition reduction 0.5 | V2 的同构 PyTorch 移植，TF SAME 底／右不对称 padding、BatchNorm `eps=0.001` |
| FER+ 任务 | MMIN 提取器分类头 `n_classes=8` | 公开 FER+ 八类。独立发布的 V2 冻结权重 |
| 训练配置 | MMIN 通用训练入口给出 batch 64、100 epoch、Nesterov、初始 LR 0.001、milestone 50/75。提取器另指向本地 `epoch-200` | LYX V2 seed 42，batch 128，Adam 0.001、24 轮、FER+ Validation macro-F1 选模。上游提取 checkpoint 不公开，通用训练脚本无法确认产生过发布缓存的权重 |
| 人脸输入 | 已裁剪人脸调整为 64×64 灰度，固定 `(x − 131.0754) / 47.858177` | 完全采用这两个归一化常数。YuNet/SFace 五点对齐与视频轨迹来自 LYX V2 |
| 输出层 | `fc` 标识最后一层全局平均池化的原生 342 维激活，其后才是 FER+ 八类分类头 | 同一池化层，每帧 342×float32。接受帧等权均值，累加 float64、写出 float32 |
| 无效帧和话语 | 上游输入接口接受预先裁好的人脸。单张缺失帧默认零输出 | 只有通过匹配与质量过滤的帧进入编码器。无有效帧的话语写零占位、`valid=false` 与明确原因 |

MMIN 源码中 FER+ 权重路径属于作者本地环境。公开权重请求及既有追索未提供可核验的同一 checkpoint。当前权重在排除 Train 重复像素后的独立 FER+ Validation（3,276 张）得到 Accuracy 83.06%、Macro-F1 62.19%、Weighted-F1 82.48%，最优为第 24 轮。再次训练另一份同构同任务模型缺少更可信的上游配置或权重依据，保留已经通过验证的这一份。 [训练源码](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/run_dense_net.py) · [MMIN 权重问题](https://github.com/AIM3-RUC/MMIN/issues/13) · [LYX FER+ 完整训练收据](../extractor_reconstruction_v2/formal/MELD_DENSENET_TRAINING_REPORT.md) · [权重选择与 SHA-256](../extractor_reconstruction_v2/formal/meld/TRAINING_RECEIPT.json)

## 端到端复现验收

使用冻结 Canonical 的话语身份、源话语序号及原始话语顺序。原 MP4 每次读取与清单中的 SHA-256 对照，缺失文件保留行。已切成话语的 MELD MP4 预处理直接解码各自时间窗，并在镜头内部完成身份、嘴部运动和同步验证。最后由统一编码器推理并生成 `features`、`dialogue_id`、`utterance_id`、`utterance_index`、`source_utterance_index`、`input_sha256`、`valid`、`missing_reason`、`label_mask`。监督掩码记录与视觉有效标记独立。 [原视频预处理和输出检查](meld_visual.py) · [统一编码器](denseface.py) · [匹配和覆盖](SPEAKER_MATCHING_AND_COVERAGE_AUDIT.md)

Validation 全部 1,109 条从原 MP4 重跑，得到 `[1109,342]` float32，全部有限，445 条有效，664 条显式缺失。编码器处理了 9,147 张通过筛选的脸部裁剪。前 128 条的重复推理最大误差为 0。与历史 V2 产物比较，所有键、源视频 SHA、有效位及缺失原因逐条相同。445 条有效向量的最大绝对差 `5.96×10⁻⁷`，平均绝对差 `4.25×10⁻⁸`，RMSE `6.45×10⁻⁸`，最小余弦 `0.999999999999968`。编码器另用 177 张 V2 灰度验收裁剪在同为 CPU 的条件验证逐位一致。正式实验沿用已签名的 V2 原视频包作为相同配方的冻结产物。 [Validation 原视频收据](evidence/meld_visual/VALIDATION_RAW_RECEIPT.json) · [编码收据](evidence/meld_visual/VALIDATION_EMBEDDING_RECEIPT.json) · [逐键历史等价性收据](evidence/meld_visual/VALIDATION_HISTORICAL_PARITY.json) · [原正式 V2 清单](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json) · [共享编码器核验](DENSEFACE_CROSS_DATASET_COMPARISON.md)

Train 全部 9,989 条从原 MP4 重跑，得到 `[9989,342]` float32，全部有限，4,012 条有效，5,977 条显式缺失，编码 79,262 张通过筛选的脸部裁剪。重复推理最大误差为 0。与历史 V2 的全部键、源视频 SHA、有效位、缺失原因、监督掩码逐条相同。4,012 条有效向量的最大绝对差 `1.07×10⁻⁶`，平均绝对差 `4.29×10⁻⁸`，RMSE `6.49×10⁻⁸`，最小余弦 `0.999999999999941`。原视频 CPU 匹配使用 12 个进程。FP32 编码在原服务器物理 GPU 0 Titan XP 上用时 87.11 秒，按 2 秒采样记录整卡峰值 1,043 MiB。 [Train 原视频收据](evidence/meld_visual/TRAIN_RAW_RECEIPT.json) · [编码收据](evidence/meld_visual/TRAIN_EMBEDDING_RECEIPT.json) · [逐键历史等价性收据](evidence/meld_visual/TRAIN_HISTORICAL_PARITY.json) · [环境、计划与日志 SHA-256](evidence/meld_visual/TRAIN_REPLAY_ENVIRONMENT.json)

## CMERC 官方对照

CMERC 的 MELD 官方视觉保存在 `MELD_features_raw1.pkl` 的零基槽 5。整包 SHA-256 为 `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0`，与 MMGCN 的发布包逐字节相同。发布包在不同对话使用 float64 或 float32，模型入口按 float32 使用。官方非零向量与 V2 / 本次重跑共同有效的键为 Train 2,786、Validation 421。训练与验证均独立对照历史 V2 与现场重跑产物，两个版本得到相同预测指标。每模态仅用上述 Train 拟合 StandardScaler，使用固定 Ridge `alpha=1` 分类。文本为同一 LYX RoBERTa 四层均值，音频为同一官方缓存。该计算是特征行为诊断，正式模型结果由 A–D 对照报告给出。IEMOCAP 的 C100 架构在对应的数据集内对照。 [官方缓存对齐审计](../hybrid_feature_reproduction/HYBRID_FEATURE_ALIGNMENT_AUDIT.md) · [同键估计方法](meld_visual_audit.py) · [分类指标及各类别结果](evidence/meld_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)

| Validation 共同有效队列 | Accuracy | Weighted-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| 固定 LYX 文本 + 官方音频 | 63.42% | 60.56% | 40.89% |
| 官方视觉单模态 | 38.48% | 25.71% | 10.14% |
| V2 / 现场重跑视觉单模态 | 42.76% | 30.66% | 15.14% |
| 固定文本音频 + 官方视觉 | 64.13% | 61.62% | 41.73% |
| 固定文本音频 + V2 / 现场重跑视觉 | 63.90% | 61.02% | 41.35% |

Validation 上重建视觉比固定文本音频提高约 0.46 个 W-F1 百分点，官方视觉提高约 1.05 个百分点。重建与官方的共同有效向量中位余弦约 0.2951、中位 Pearson 约 −0.0020。官方向量元素均值 0.0973、标准差 0.2712、中位 L2 范数 5.2465，重建分别为 0.3543、0.2273、7.6422。两个编码器的不同坐标系可产生较低的逐维相似度，指标无法单独定位差异来自权重、前端或帧汇聚。共同有效队列上的诊断仅适用于该队列。 [分布、相似度和分类收据](evidence/meld_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)

## 可运行命令

从仓库根目录执行。将 `stage` 设为新的独立目录，`python_mp4` 和 `python_encode` 指向既有环境。正式 Validation 的 `--selection` 绑定按盲审流程保留的原 V2 策略。另建输出目录用于干净与新的输入，二者使用同一许可、同一 `match` 和 `encode`。输入更换通过 `--media-override` 提供启用许可校验的 JSON，行只能携带 `dialogue_id`、`utterance_id`、`source_utterance_index`、`video_path`、`video_sha256`。本轮仅对干净视频执行。

```bash
stage=features_reconstructed_v2/av_rebuild_20261204/replay_01
python_mp4=features_reconstructed/assets/visual/venv/bin/python
python_encode=/data2/yb/conda_envs/cmerc-xp-repro/bin/python
weight=features_reconstructed_v2/formal/meld/run_seed42/denseface_ferplus_frozen.npz
weight_sha=6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39

"$python_mp4" -B -m audio_visual_reconstruction.meld_visual match \
  --output "$stage/meld_visual" --split validation --workers 12
"$python_encode" -B -m audio_visual_reconstruction.meld_visual encode \
  --output "$stage/meld_visual" --split validation --device cuda:0 \
  --weights "$weight" --weights-sha256 "$weight_sha" \
  --selection audio_visual_reconstruction/evidence/meld_visual/MATCHER_SELECTION_RECEIPT.json
```

如需对 Test 重新前向，两条命令均须改为 `--split test` 并追加以下三项。`FORMAL_STAGE` 指向正式对照目录，`PERMIT_SHA` 取自全局校验产物，许可在全部 80 个 downstream 选模收据检查完成后生成。编码命令删除 `--selection`，选择状态来自许可绑定的 Validation 收据。正式训练对照依赖已核验的原视频签名包，现场复跑范围为 Train 和 Validation。

```bash
--freeze "$FORMAL_STAGE/FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE.json" \
--freeze-sha256 "$PERMIT_SHA" \
--validation-receipt audio_visual_reconstruction/evidence/meld_visual/VALIDATION_EMBEDDING_RECEIPT.json
```

运行时检查已验证四项继承的标签与元数据单元测试。无许可的实际 Test 调用在初始化媒体之前退出。使用模拟许可验证 79 个模型、已接触 Test 标签、代码摘要改动、Validation 收据摘要改动均触发拒绝。验证许可的流程没有打开 Test 视频或标签。 [继承的边界测试](../extractor_reconstruction_v2/formal/speaker/test_inference.py)

| 绑定资产 | SHA-256 |
| --- | --- |
| 本轮 `meld_visual.py` | `a8b19250c9cc55110d3f6b25076a4dfa536c75603a633a65b00eaecb36c23622` |
| 冻结原生 DenseFace 权重 | `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39` |
| 选模及盲审收据 | `9c311e874c366da015eb904b6d58177f90e66cda64e820d1497219058e2432df` |
| Train 原视频审查收据 | `6a2beec114274007f500a6611fe6335a33ab6a73c27f614a784d75fb3f986bb1` |
| Train 编码验收收据 | `1e519e504440b6eaab168607ae3dfddb2fd29b07081eba408fdbecba08f5aed6` |
| Train 新特征 NPZ | `5b802ba8d0373af1302b2f4f277e4aaad8db4caa5bfeb1eda148425bdfaccb99` |
| Validation 原视频审查收据 | `2a3f9e205776692e64d97103988cb49ccf777acf676c1872e6e600621d473d65` |
| Validation 编码验收收据 | `c598c964a3934688bad393cdf874bc84afa06014c847e0ddc2380d7ac6e03fad` |
| Validation 新特征 NPZ | `a3fb7cb3fce8ecda04303a0b80821497bdba7186e488df26ad8032219b7227e4` |
