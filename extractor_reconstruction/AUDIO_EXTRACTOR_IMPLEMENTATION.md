# 音频提取链

| 数据集 | 已实现链路 | 输出 |
| --- | --- | --- |
| IEMOCAP | 话语 WAV → 单声道 PCM16、16 kHz → audEERING 标准 IS10 functionals | 每条话语 1,582 维 float32 |
| MELD | 话语 MP4 的第一路音轨 → 相同的 PCM 处理 → IS13 ComParE 6,373 维 → Train-only 缩放与 L2-SVM 坐标选择 1,611 维 → 新上下文 BiGRU `utter` | 每条话语 300 维 float32 |

运行入口为 `audio/pipeline.py`。openSMILE 官方 Linux x86_64 v3.0.2 归档已下载，SHA-256 为 `416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9`。归档内二进制 banner 报告内部版本 3.0.1 和构建时间 2023-10-19，二进制 SHA-256 为 `17518da14793554b3a524f06340d4d7b79914d60d6aac261ea0d7175fe862b4e`。完整配置树、依赖 include、原 ZIP 和 FFmpeg 二进制见本地生成的 `../features_reconstructed/assets/audio/open_smile_assets.json`。现有 `multimodalerc310` 的 imageio FFmpeg 7.0.2 文件 SHA-256 为 `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99`。 [audEERING 官方发布](https://github.com/audeering/opensmile/releases/tag/v3.0.2) · [ComParE 配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS13_ComParE.conf)

FFmpeg 固定 `-map 0:a:0 -ar 16000 -ac 1 -c:a pcm_s16le`。IEMOCAP 输入已切分的单话语 WAV，MELD 输入已切分的单话语视频中的第一路音频。两者均保留原话语边界，未重复切段。每个源文件先做 SHA-256，随后写入独立临时目录，openSMILE 输出的有序 CSV 字段做整表一致性检查。选定配方下实际字段顺序保存在中间 NPZ 的 `column_names`（字符串），LF 拼接摘要写入对应 JSON。 [实施代码](audio/pipeline.py)

## IEMOCAP 标准与兼容 IS10

| 配方 | 328 条共同 Canonical Train WAV | 字段顺序 SHA-256 | 与发布参考简单逐坐标 MAE |
| --- | ---:| --- | ---:|
| 标准 `IS10_paraling.conf` | 328 × 1,582、全部有限 | `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c` | 30.9417 |
| `IS10_paraling_compat.conf` | 328 × 1,582、全部有限 | `4494c8bf8fb393755f1b6316f4f42fc9db539b9d2b863400435c757e000c155a` | 32.7766 |

两者的列名在零基 1580 处不同，分别为 `F0final__Turn_onsetRate` 和 `F0final__Turn_numOnsets`。共同样本中没有两配置逐元素完全相同的向量。发布参考的原列名及可能的外部后处理未知，逐坐标数值仅作为诊断。选择标准配置是因为它是当前官方首选 IS10 定义，且这组 Train 话语的参考偏差较小。此次保留原始 IS10 数值尺度，额外标准化参数为空。 [官方标准配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling.conf) · [官方兼容配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling_compat.conf) · [本地对比记录](../features_reconstructed/assets/audio/smoke/profile_comparison.json)

IS10 家族的证据来自 CMERC 的上游特征与相关论文。历史生产的二进制、WAV 预处理、递归配置及外部标准化仍缺失。当前的 1,582 维输出仅保证公开配置和模型接口兼容。 [前次资产恢复](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)

## MELD 新选择器与新 BiGRU

MELD 公开说明提及 L2/SVM，作者 issue 另给出 PCA 的描述。定向恢复未找到能绑定至发布 1,611 维坐标的参数，因此原 `audio_weights_emotion.hdf5` 与新坐标严格隔离。新配置先在所有可用 Train 音频上拟合 `StandardScaler`，再用有标签的 Train 话语优化 `LinearSVC(C=0.01)` 对应的 L2 squared-hinge 目标。按跨 one-vs-rest 类别的系数 L2 范数取 1,611 列，分数平局以原列序决胜，输出按原列序排列。Train 缩放与选择参数和新的编码器权重存入同一无 pickle NPZ，模型选择依据 Validation 的 weighted F1，平局取最早达到的轮次。 [MELD 论文](https://aclanthology.org/P19-1050/) · [作者 PCA 评论](https://github.com/declare-lab/MELD/issues/4) · [前次资产恢复](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)

MELD arXiv v5 明确记载 IS13 ComParE 及 6,373 个描述符。M³Net 上游附录对 MELD 使用 IS10 的表述与这条一手来源冲突。本次沿 MELD 作者的公开 6,373 维路线重建。旧 `audio_weights_emotion.hdf5` 的历史查验 SHA-256 为 `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da`，仅用其结构配置作参照。 [MELD arXiv v5](https://arxiv.org/pdf/1810.02508v5#page=6) · [旧权重审计](../audits/cmerc_feature_extractor_20261129/AUDIO_EXTRACTOR_AUDIT.md)

新上下文模型是正反向各 150 hidden units 的 GRU，使用 tanh、`reset_after=False`，循环门显式采用旧 Keras hard sigmoid 的 `clip(0.2*x+0.5,0,1)`。masked step 沿各自方向保留上一状态，反向复序后再拼接。缺失话语保留在时序中，方向状态在内部照常传播，最终文件把对应行写成全零并记录 `valid=false` 及具体原因。监督权重排除 padding、缺失音频和无标签话语。300 维接口取 `utter` 拼接，临时七分类头用于训练和 Checkpoint 选择。 [Keras 2.2.0 双向层](https://github.com/keras-team/keras/blob/2.2.0/keras/layers/wrappers.py#L487-L515) · [原 HDF5 后半链验证](../audits/cmerc_feature_extractor_20261129/CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)

## Clean smoke 与运行证据

使用本地 TensorFlow 2.14 跑通 MELD 145 Train / 158 Validation 话语的真实原始 MP4 音频，得到 6,373 维有限向量。小样本选择器与两轮新 BiGRU 实际完成训练，选中第 2 轮。300 维 Validation 输出独立重复推理逐元素一致。该小样本权重只用于工程验收，正式脚本会拒绝将它用于完整划分。IEMOCAP 的兼容配置在 439 Validation WAV 上做两次完整解码和 openSMILE 提取，所有数组逐元素一致。 [重复性记录](../features_reconstructed/assets/audio/smoke/repeatability.json)

正式训练源码另在 biggpu 宿主机 GPU 3 上使用 TensorFlow 2.20.0、Keras 3.12.0 验证。145 条 Train、158 条 Validation 的两轮真实训练用时 14.9 秒，选中第 2 轮。对 Train 的 Dialogue 125、Utterance 3 的真实音频缺失，GPU 上正反向状态分别与对应方向的相邻状态逐元素相等。九个话语的 300 维表示全部有限，独立执行两次得到相同数组。循环门通过旧 hard sigmoid 的斜率核验，`reset_after=False`，导出边界对缺失行写入显式零占位。 [GPU 掩码核验](../features_reconstructed/assets/audio/smoke/formal_snapshot_gpu3/mask_gpu_verification.json)

同一 GPU 训练产生的 NPZ 已移至本地，由 TensorFlow 2.14.0 CPU 加载。以共享清单的 21 条 Train 与 18 条 Validation 分别进行独立音轨解码、声学提取与 300 维推理。每个集合内两次输出逐元素一致，实际缺失行保留明确标记和零占位。跨环境读取按权重文件 SHA-256 核验。 [跨环境核验](../features_reconstructed/assets/audio/smoke/formal_snapshot_gpu3/cross_environment_verification.json)

共享的 Clean Smoke 清单 SHA-256 为 `132de4c5cbca15e36243326e2cf117b0d6cebc52334dd91cd1b2267f48312453`。输出按统一的 Dialogue ID、Utterance ID 和时间序列顺序写入 `../features_reconstructed/{IEMOCAP,MELD}/audio/smoke_{train,validation}.npz`。IEMOCAP 标准 IS10 分别为 80 × 1582 和 108 × 1582，MELD 新 BiGRU 分别为 21 × 300 和 18 × 300。四个文件均为 float32、全体有限，且这批样本没有缺失音频。功能检查只使用未扰动的 Train/Validation 原始媒体。本轮所用相同接口在以后可以消费重新定位的 WAV 或 MP4。

测得四线程并发时 IEMOCAP 标准 IS10 为约 22 条/秒，MELD ComParE 为约 18–19 条/秒。不同算力和音轨长度下需以实测重新估算。整批 MELD Train/Validation ComParE 是拟合的新过程的中间数据，冻结后的正式导出由统一验收控制。

按上述四并发测量推算，IEMOCAP 三个集合共 7,433 条，声学提取约 5.6 分钟。MELD Test 共 2,610 条，前端约 2.3–2.4 分钟。正式 MELD Train 和 Validation 可以复用已核验的声学缓存，三个集合另计一次 BiGRU 推理和 I/O。最终两套 float32 音频矩阵本体约占 60.5 MiB，加上键、缺失标记和收据。

## 正式运行与 SHA-256 核验

完整 MELD 中间声学缓存从 9,989 Train / 1,109 Validation 条话语生成，耗时分别为 201.72 秒（12 并发）和 62.02 秒（4 并发）。两集合各一条媒体缺失，保留原 ID、时间位置及原因。以 `(dialogue_id, utterance_id)` 和源文件 SHA-256 逐条重新绑定到共享时序清单，Train 有 87 行位置变化，Validation 有 8 行。

MELD 新选择器在 9,988 条有效 Train 话语上优化七个 L2 squared-hinge primal 目标，包含与 `LinearSVC` 相同的截距正则化。liblinear 的串行和并行路径均未在试跑时限内返回，后来使用 SciPy L-BFGS-B 和稠密矩阵乘法求解同一个目标。145 条真实 Train 话语的小样本核验中，该求解器与高精度 liblinear 选出相同的 1,611 列，目标差为 `1.8e-12`。正式选择器耗时 150.46 秒，2,149 次迭代，总目标 `106.87071305571818`，终点最大绝对梯度 `2.64137e-5`。只使用这份已收敛且来源可核验的 Train 选择器进入 BiGRU 训练。 [LinearSVC 文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) · [SciPy L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html) · [求解器源码](audio/select_primal_vectorized.py) · [正式选择器收据](../features_reconstructed/assets/audio/meld_fit/primal_vectorized/selector_1611.json)

选择器 NPZ SHA-256 为 `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9`。`fit-meld --selector` 逐项检查 Canonical、角色、来源缓存、字段顺序、形状及收敛收据，再使用既定 10 轮、最大 batch 16、Validation weighted F1 的新 BiGRU 训练配置。早期未完成求解的作业未进入 GRU 训练。

正式 BiGRU 使用 biggpu 宿主机 GPU 2（UUID `GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4`）和 TensorFlow 2.20.0 / Keras 3.12.0。9,988 条有效 Train 用于训练，1,108 条有效 Validation 用于选择，10 轮耗时 103.06 秒。选中第 4 轮，Validation weighted F1 为 0.387413。冻结 NPZ SHA-256 为 `f5e5537fe396443b649efa7da7461910ff40a57c976a99370c92c566bb627d9e`。 [正式模型收据](../features_reconstructed/assets/audio/meld_fit/meld_bigru_frozen.json)

正式权重和选定 IS10 配方冻结后，四个共享 Clean Smoke 音频分片重新独立解码和提取两次，尺寸分别为 `80×1582`、`108×1582`、`21×300`、`18×300`，全部为有限 float32，重复结果逐元素相等，话语 ID、时序和源 SHA-256 完全匹配。正式 MELD 权重对缺失的 Train 话语 125/3 也产生了约定的零占位和原因，其余八条非缺失话语保持非零。 [正式音频冻结收据](../features_reconstructed/assets/audio/audio_frozen.json) · [正式 Clean Smoke 核验](../features_reconstructed/assets/audio/final_smoke/smoke_verification.json)

`audio/pipeline.py freeze` 写入所选 IS10 及 MELD ComParE 字段顺序、FFmpeg 与 openSMILE 配置树的 SHA-256、正式 MELD 权重摘要。全量原始清单随后还须通过共享 `extractor_config.json` 核验。既有 ComParE Train/Validation 缓存用于正式输出前逐条验证 ID、新时间索引和源 SHA-256。Test 缓存和导出都拒绝带有 `label` 或 `label_source` 的清单。

完成共享验收后，在项目环境中运行下面的命令。`AUDIO_WORKERS` 默认 8，可以按 CPU 调度设定。

```bash
AUDIO_PYTHON=/home/yangbin/miniconda3/envs/multimodalerc310/bin/python \
  bash CMERC/extractor_reconstruction/audio/run_full.sh
```
